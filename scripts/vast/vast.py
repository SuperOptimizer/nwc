#!/usr/bin/env python3
"""scripts/vast/vast.py CMD ...: the vast.ai backend of the pod scripts (scripts/vast/*.sh, installed into PODS=/data/nwc-vast).

  search [--bid] [--n N] [--json]   offers that pass the filters below, cheapest first
  deploy NAME [--bid|--ondemand] [--maxdph X]   rent the cheapest offer (interruptible by default), wait for ssh
  status                             every nwc-* instance: name id status gpu $/h ssh-address [bid] (writes PODS/NAME/ssh)
  terminate NAME                     destroy instance nwc-NAME
  rebid NAME FACTOR MAX              raise an interruptible instance's bid (train.sh, while it is outbid)
  stop NAME / start NAME             stop an instance (its disk kept: what an outbid does) / start it again
  sweep [GRACE]                      destroy the nwc-* instances no live process owns (PODS/NAME/owner), GRACE s old
  spend [RATE [CLASS [NAME]]]        $/h by purpose against PODS/caps (gate, perf, mega-train, general, total) of every running nwc-* instance, and the account's credit

Ranking: by the job's cost on the host - rate x (its hours + its download time at the host's measured speed) + GB in x
$/GB in + GB out x $/GB out - with VAST_JOB one of PROFILES (light, gate, bench, mega-val, mega-a, mega-b; heavy =
mega-b); jobs of 5 GB or more leave out hosts under VAST_MIN_DOWN Mbit/s (200).
Filters (env overrides): verified, reliability2 >= VAST_REL (0.95), inet up and down <= VAST_NET_TB ($10/TB: $3 left out every 5060 Ti at 64 GB RAM, 2026-12-14; the ranking costs the traffic), storage
<= VAST_STORAGE ($/GB/month, 0.30), GPU RAM >= VAST_GPU_GB (15.5), CPU cores >= VAST_CPUS (8), RAM >= VAST_RAM_GB (30),
disk >= VAST_DISK (100 GB), sm_120 first (compute_cap 1200; VAST_CC=any for every Blackwell/Ada/Ampere card), driver
CUDA >= VAST_CUDA (12.8; 13.1 for a day: mcc wrote PTX 9.1, which a CUDA 13.0 driver could not load for the ptxas ref, until mcc 6d0932d wrote 9.0 again, 2026-12-14). The key is ~/vastai (never printed). Image: VAST_IMAGE, default the pod image deploy.sh names (mcc rootfs).
Entry point: runtype "args" keeps the image's own (start-container: dropbear on 22 with PUBLIC_KEY); vast's "ssh" runtype
replaces it with its own sshd setup, which our FROM-scratch image does not have (ssh refused, 2026-12-11). Port 22 is
published with the "-p 22:22" env entry and reached at the instance's public address and mapped port.
"""
import json, os, sys, time, urllib.request, urllib.error

API = "https://console.vast.ai/api/v0/"
PODS = os.environ.get("PODS", "/data/nwc-vast")
KEY = open(os.path.expanduser(os.environ.get("VAST_KEYFILE", "~/vastai"))).read().strip()

def call(method, path, body=None):
    req = urllib.request.Request(API + path, data=None if body is None else json.dumps(body).encode(), method=method,
                                 headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    for t in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:300]
            if e.code in (429, 500, 502, 503, 504) and t < 3:
                time.sleep(5 * (t + 1)); continue
            raise SystemExit(f"vast: {method} {path.split('?')[0]}: HTTP {e.code}: {msg}")
        except (urllib.error.URLError, TimeoutError) as e:
            if t < 3: time.sleep(5 * (t + 1)); continue
            raise SystemExit(f"vast: {method} {path.split('?')[0]}: {e}")

def env(k, d): return type(d)(os.environ.get(k, d))

def search(bid=True, n=400):
    ng = env("VAST_NGPU", 1)
    q = {"rentable": {"eq": True}, "rented": {"eq": False}, "verified": {"eq": True}, "num_gpus": {"eq": ng},
         "reliability2": {"gte": env("VAST_REL", 0.95)},
         "inet_down_cost": {"lte": env("VAST_NET_TB", 10.0) / 1000}, "inet_up_cost": {"lte": env("VAST_NET_TB", 10.0) / 1000},
         "gpu_ram": {"gte": env("VAST_GPU_GB", 15.5) * 1024}, "cpu_cores_effective": {"gte": env("VAST_CPUS", 8)},
         "cpu_ram": {"gte": env("VAST_RAM_GB", 30) * 1024}, "disk_space": {"gte": env("VAST_DISK", 100)},
         "cuda_max_good": {"gte": env("VAST_CUDA", 12.8)}, "type": "bid" if bid else "on-demand",
         "order": [["dph_total", "asc"]], "limit": n}
    cc = os.environ.get("VAST_CC", "1200")
    if cc != "any": q["compute_cap"] = {"eq": int(cc)}
    if os.environ.get("VAST_GPU_NAME"): q["gpu_name"] = {"eq": os.environ["VAST_GPU_NAME"]}
    excl = {g.strip() for g in os.environ.get("VAST_GPU_EXCL", "").split(",") if g.strip()}   # (e.g. "RTX 5090": any other card)
    offers = call("POST", "bundles/", q).get("offers", [])
    out = []
    for o in offers:
        if (o.get("storage_cost") or 0) > env("VAST_STORAGE", 0.30): continue
        if o.get("gpu_name") in excl: continue
        # (the hourly price we pay: a bid at the offer's minimum plus a margin, else the on-demand total; storage on top)
        disk = env("VAST_DISK", 100)
        stor = (o.get("storage_cost") or 0) * disk / 730
        if bid:
            mb = o.get("min_bid") or o.get("dph_base") or o["dph_total"]
            o["_price"] = round(mb * env("VAST_BID_MARGIN", 1.15) + 0.001, 4)
            o["_rate"] = o["_price"] + stor
        else:
            o["_price"] = None
            o["_rate"] = o["dph_total"]
        # (the score: what the job costs on this host - the rate over its hours, plus the rate over the time its
        # downloads take at the host's measured speed, plus its GB in and out at the host's $/GB. Download is billed
        # on many hosts, so a job that pulls tens of GB goes to the near-free bandwidth ones; PROFILES below)
        gi, go, hrs = traffic()
        down = max(o.get("inet_down") or 1, 1)   # Mbit/s
        fetch_h = gi * 8000 / down / 3600
        o["_score"] = o["_rate"] * (hrs + fetch_h) + gi * (o.get("inet_down_cost") or 0) + go * (o.get("inet_up_cost") or 0)
        if gi >= 5 and down < env("VAST_MIN_DOWN", 200): continue
        out.append(o)
    out.sort(key=lambda o: o["_score"])
    return out

# GB in, GB out and hours of a job type (VAST_JOB), measured where it could be: mega's from aab4's sizes (2026-12-11:
# S3 CT ~30 GB of 1000 crops, HF crops 17 MB a pair, weights 0.6-0.7 GB, a 1.7 GB checkpoint a resume); a gate's the
# image (50 MB), the winding refs (zstd) and its kernel cache bundle. VAST_GB_IN / VAST_GB_OUT / VAST_HOURS override;
# the measured bytes of past instances are in PODS/usage.log.
PROFILES = {
    "light": (0.0, 0.0, 1.0),
    "gate": (3.0, 1.0, 0.5),
    "bench": (0.5, 0.1, 0.5),
    "mega-val": (2.0, 0.5, 1.0),
    "mega-a": (35.0, 4.0, 8.0),
    "mega-b": (48.0, 4.0, 8.0),
    "heavy": (48.0, 4.0, 8.0),
    "mega-ssl": (70.0, 4.0, 8.0),   # (aab4: ~2000 crops of 256^3 u8 over ~20 scans + pair targets, M3)
}
def traffic():
    gi, go, h = PROFILES.get(os.environ.get("VAST_JOB", "light"), PROFILES["light"])
    return (env("VAST_GB_IN", gi), env("VAST_GB_OUT", go), max(env("VAST_HOURS", h), 0.05))

def line(o):
    return (f'{o["id"]:>9} {o["gpu_name"]:<16} cc{o.get("compute_cap")} {o["gpu_ram"]/1024:4.1f}GB ${o["_rate"]:.3f}/h '
            f'job${o["_score"]:.3f} '
            f'net${o.get("inet_down_cost",0)*1000:.2f}/{o.get("inet_up_cost",0)*1000:.2f}TB dn{o.get("inet_down",0):.0f}Mb '
            f'cpu{o.get("cpu_cores_effective",0):.0f} ram{o.get("cpu_ram",0)/1024:.0f}G disk{o.get("disk_space",0):.0f}G '
            f'${o.get("storage_cost",0):.2f}/GB/mo rel{o.get("reliability2",0):.3f} {o.get("geolocation","")}'
            + (f' {o.get("num_gpus")}x pcie{o.get("pcie_bw",0):.1f}GB/s lanes{o.get("gpu_lanes") or "-"}' if (o.get("num_gpus") or 1) > 1 else ''))

def instances():
    return [i for i in call("GET", "instances/?owner=me").get("instances", []) if (i.get("label") or "").startswith("nwc-")]

def sshline(i):
    p = (i.get("ports") or {}).get("22/tcp")
    ip = i.get("public_ipaddr")
    if not p or not ip: return None
    port = p[0].get("HostPort") if isinstance(p, list) else p
    return (f'ssh -p {port} -i $HOME/.ssh/id_ed25519 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null '
            f'-o ConnectTimeout=10 -o ServerAliveInterval=30 -o ServerAliveCountMax=4 root@{ip.strip()} "$@"')

def status(quiet=False):
    rows = []
    for i in instances():
        n = i["label"]; d = os.path.join(PODS, n[4:]); os.makedirs(d, exist_ok=True)
        s = sshline(i)
        if s and i.get("actual_status") == "running":
            open(os.path.join(d, "ssh"), "w").write(s + "\n")
        st = i.get("actual_status") or i.get("cur_state") or "?"
        # (an interruptible instance outbid is stopped by vast: "exited" with intended "running", or cur_state stopped)
        # (seen 2026-12-11: an outbid instance goes actual "exited", intended and cur_state "stopped"; it runs again when
        # its bid is the highest)
        if i.get("is_bid") and st not in ("running", "loading", "created"):
            st = "PREEMPTED"
        rows.append((n, str(i["id"]), st.upper(), i.get("gpu_name", "?"), f'${i.get("dph_total", 0):.3f}/h',
                     (f'{i.get("public_ipaddr","").strip()} {((i.get("ports") or {}).get("22/tcp") or [{}])[0].get("HostPort","")}'
                      if s else "starting"), "bid" if i.get("is_bid") else "ondemand"))
    if not quiet:
        for r in rows: print("\t".join(r))
    return rows

def find(name):
    for i in instances():
        if i["label"] == "nwc-" + name: return i
    return None

def deploy(name, bid=True, maxdph=None):
    if find(name): raise SystemExit(f"vast: nwc-{name} exists already")
    image = os.environ.get("VAST_IMAGE") or default_image()
    pk = open(os.path.expanduser("~/.ssh/id_ed25519.pub")).read().strip()
    d = os.path.join(PODS, name); os.makedirs(d, exist_ok=True)
    tried = 0
    # (not on a machine one of ours is on: a second bid there outbid our own first one - 2026-12-11 - and a machine
    # lost takes one instance, not two)
    mine = {i.get("machine_id") for i in instances()} | blacklisted()
    for o in search(bid):
        if o.get("machine_id") in mine: continue
        # (skipped, not the end: the offers are in score order, not rate order - the best-scored one over the ceiling
        # ended the search with cheaper ones behind it)
        if maxdph is not None and o["_rate"] > maxdph: continue
        tried += 1
        if tried > 4: break
        if os.environ.get("VAST_NOSPEND") != "1" and spend(o["_rate"], os.environ.get("VAST_CLASS") or klass(name), name):
            raise SystemExit("vast: over the spend cap")
        body = {"client_id": "me", "image": image, "disk": env("VAST_DISK", 100), "label": "nwc-" + name,
                "runtype": "args", "env": {"PUBLIC_KEY": pk, "-p 22:22": "1"}}
        if bid: body["price"] = o["_price"]
        r = call("PUT", f"asks/{o['id']}/", body)
        if not r.get("success") or not r.get("new_contract"):
            # (an answer of success False can still carry a new contract - an instance made: destroyed, never left;
            # the answer's instance_api_key is never printed)
            if r.get("new_contract"): call("DELETE", f"instances/{r['new_contract']}/")
            print(f"vast: offer {o['id']} refused ({r.get('error') or r.get('msg') or 'success false'})", file=sys.stderr); continue
        open(os.path.join(d, "owner"), "w").write(f'{os.environ.get("VAST_OWNER") or os.getppid()}\n')
        json.dump({"id": r["new_contract"], "offer": o["id"], "rate": o["_rate"], "bid": bid, "image": image,
                   "t": int(time.time()), "gpu": o.get("gpu_name"), "num_gpus": o.get("num_gpus"),
                   "pcie_bw": o.get("pcie_bw"), "gpu_lanes": o.get("gpu_lanes"), "machine": o.get("machine_id")},
                  open(os.path.join(d, "create.json"), "w"))
        print(f"vast: nwc-{name} = instance {r['new_contract']} on offer {o['id']}: {line(o)}")
        if os.environ.get("NOWAIT"): return 0
        if wait_ssh(name, r["new_contract"], int(os.environ.get("DEPLOYWAIT", 480))):
            if (o.get("num_gpus") or 1) > 1: p2pcheck(name)
            return 0
        # (a host that loads for 8 min - a slow image pull: 25 min on one 5060 Ti, 2026-12-11 - is left for a day)
        print(f"vast: nwc-{name} did not come up in {int(os.environ.get('DEPLOYWAIT', 480))} s: destroyed, machine "
              f"{o.get('machine_id')} left out for a day, next offer", file=sys.stderr)
        call("DELETE", f"instances/{r['new_contract']}/")
        open(os.path.join(PODS, "blacklist"), "a").write(f"{int(time.time())} {o.get('machine_id')}\n")
    raise SystemExit("vast: no offer came up" if tried else "vast: no offer passes the filters" + (f" under ${maxdph}/h" if maxdph else ""))

def p2pcheck(name):
    """A multi-GPU instance's topology as its container sees it - the GPUs, and the link matrix where the image's
    gpuinfo has one - into PODS/NAME/p2p.txt, beside what the host advertises (create.json: pcie_bw, gpu_lanes). Whether
    peer access works is a CUDA program's to say (the multi-GPU work's own check, dp.c: run it on the instance)."""
    f = os.path.join(PODS, name, "ssh")
    out = os.popen(f"sh {f} 'gpuinfo -L 2>&1; gpuinfo topo -m 2>&1 | head -20; ls /dev/nvidia[0-9]* 2>&1' 2>/dev/null").read()
    open(os.path.join(PODS, name, "p2p.txt"), "w").write(out)
    print(f"vast: nwc-{name} topology ({os.path.join(PODS, name, 'p2p.txt')}):\n{out.strip()[:600]}")

def blacklisted(days=1.0):
    """machines left out now: PODS/blacklist ("EPOCH MACHINE [HOURS]": a slow start, a day unless HOURS) and every file
    PODS/blacklists names (one path a line: the coordinator's own, so a machine one backend saw fail the other skips -
    a gate rented machine 137982 again two hours after the coordinator left it out for a slow start, 2026-12-11).
    A machine with two entries in a week is left out for the week: it was slow twice."""
    files = [os.path.join(PODS, "blacklist")]
    try: files += [l.strip() for l in open(os.path.join(PODS, "blacklists")) if l.strip() and not l.startswith("#")]
    except FileNotFoundError: pass
    now = time.time(); seen = {}; out = set()
    for fn in files:
        try: ls = open(os.path.expanduser(fn)).read().split("\n")
        except OSError: continue
        for l in ls:
            p = l.split()
            if len(p) not in (2, 3) or not p[0].isdigit() or not p[1].isdigit(): continue
            t, m = int(p[0]), int(p[1]); h = float(p[2]) if len(p) == 3 else days * 24
            if now - t < h * 3600: out.add(m)
            if now - t < 7 * 86400: seen[m] = seen.get(m, 0) + 1
    return out | {m for m, n in seen.items() if n >= 2}

def wait_ssh(name, iid, secs):
    t0 = time.time(); f = os.path.join(PODS, name, "ssh")
    while time.time() - t0 < secs:
        status(quiet=True)
        if os.path.exists(f) and os.system(f"sh {f} 'echo up' 2>/dev/null | grep -q up") == 0:
            print(f"vast: nwc-{name} ssh up in {time.time() - t0:.0f} s"); return True
        i = next((x for x in instances() if x["id"] == iid), None)
        if i is None and time.time() - t0 > 90: return False   # (a new instance is not listed at once)
        if i and (i.get("status_msg") or "").lower().startswith("error"):
            print(f"vast: {i['status_msg'][:200]}", file=sys.stderr); return False
        time.sleep(15)
    return False

def default_image():
    try:
        s = open("/data/nwc-pods/deploy.sh").read()
        return s.split("I=${IMAGE:-", 1)[1].split("}", 1)[0]
    except Exception:
        return "ghcr.io/superoptimizer/ufsm-hostfs:current"

def sweep(grace=600):
    """sweep: destroy every nwc-* instance no live process here owns - PODS/NAME/owner's pid (deploy's caller, or
    VAST_OWNER), or a gate's own pid (nwc-gate<pid>-<n>) - once it is GRACE seconds old: stopped ones too (they pay for
    their disk). A machine reboot or a killed gate leaves none up."""
    now = time.time(); n = 0
    for i in instances():
        name = i["label"][4:]; d = os.path.join(PODS, name)
        if name.startswith("pool"):   # (the warm pool's, run.sh: kept while leased or used in the last POOL_IDLE s)
            import fcntl
            try:
                lk = open(os.path.join(PODS, name + ".lock"), "w"); fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except (BlockingIOError, OSError): continue
            try: idle = now - os.path.getmtime(os.path.join(d, "used"))
            except FileNotFoundError: idle = now - (i.get("start_date") or now)
            if idle < env("POOL_IDLE", 1200): continue
            print(f"vast sweep: nwc-{name} ({i['id']}) idle {idle / 60:.0f} min: destroyed")
            call("DELETE", f"instances/{i['id']}/"); n += 1
            try: os.remove(os.path.join(d, "ssh"))
            except FileNotFoundError: pass
            continue
        # (a gate pod in the warm pool, PODS/warm/NAME, is owned by its reaper - intgate.sh's, which ends it unclaimed)
        if os.path.exists(os.path.join(PODS, "warm", name)): continue
        pid = None
        try: pid = int(open(os.path.join(d, "owner")).read().split()[0])
        except Exception:
            if name.startswith("gate"):
                try: pid = int(name[4:].split("-")[0])
                except ValueError: pass
        alive = False
        if pid:
            try: os.kill(pid, 0); alive = True
            except ProcessLookupError: alive = False
            except PermissionError: alive = True
        age = now - (i.get("start_date") or now)
        if alive or age < grace: continue
        print(f"vast sweep: nwc-{name} ({i['id']}, {i.get('actual_status')}, {age / 60:.0f} min) has no live owner"
              f"{f' (pid {pid} gone)' if pid else ''}: destroyed")
        call("DELETE", f"instances/{i['id']}/"); n += 1
        try: os.remove(os.path.join(d, "ssh"))
        except FileNotFoundError: pass
    return n

def terminate(name):
    i = find(name)
    try: os.remove(os.path.join(PODS, name, "ssh"))
    except FileNotFoundError: pass
    if not i:
        print(f"vast: no nwc-{name}", file=sys.stderr); return 1
    call("DELETE", f"instances/{i['id']}/")
    print(f"vast: nwc-{name} ({i['id']}) destroyed"); return 0

def caps():
    """PODS/caps: "CLASS $/h" lines - gate, perf, mega-train, general - and "total $/h"; each purpose has its own cap so a
    long training run cannot starve the gates, or the reverse, and the total bounds them all. Defaults: gate 1.50, perf
    1.00, mega-train 2.50, general 1.00, total 2.50 (the user's cap, 2026-12-11; raised to ~5.00 for mega's SSL
    pretraining, M3, Dec 16-27, by editing the file, and back after)."""
    c = {"gate": 1.50, "perf": 2.00, "mega-train": 2.50, "general": 1.00, "total": 2.50}
    try:
        for l in open(os.path.join(PODS, "caps")):
            p = l.split()
            if len(p) >= 2 and not p[0].startswith("#"): c[p[0]] = float(p[1])
    except FileNotFoundError: pass
    return c

def budget(credit):
    """PODS/budget: the phase's cumulative budget - "phase NAME", "NAME DOLLARS START_CREDIT" lines (setup 100 102.68:
    the user's ~$100 for all testing and setup, 2026-12-11; fullrun 1000 for mega's full run, switched to by the user
    once they top up and say go: its line gets the credit then). Spent = the phase's start credit - the credit now.
    Warnings at 50, 75, 90 % (once each, PODS/budget.log and the spend line); at 100 % everything but gates is refused.
    Returns (phase, spent, dollars, frac)."""
    ph, lines = "setup", {}
    try:
        for l in open(os.path.join(PODS, "budget")):
            p = l.split()
            if not p or p[0].startswith("#"): continue
            if p[0] == "phase" and len(p) > 1: ph = p[1]
            elif len(p) >= 3: lines[p[0]] = (float(p[1]), float(p[2]))
    except FileNotFoundError: pass
    if ph not in lines: return (ph, 0.0, 0.0, 0.0)
    dollars, start = lines[ph]
    spent = max(start - credit, 0.0); fr = spent / dollars if dollars else 0.0
    wl = os.path.join(PODS, "budget.warned")
    try: done = set(open(wl).read().split())
    except FileNotFoundError: done = set()
    for lv in (50, 75, 90, 100):
        k = f"{ph}:{lv}"
        if fr * 100 >= lv and k not in done:
            msg = (f"{time.strftime('%m-%d %H:%M')} vast budget WARNING: {ph} at {fr * 100:.0f} % (${spent:.2f} of ${dollars:.0f})"
                   + (": non-gate spending paused" if lv == 100 else ""))
            open(os.path.join(PODS, "budget.log"), "a").write(msg + "\n"); print(msg, file=sys.stderr)
            open(wl, "a").write(k + "\n")
    return (ph, spent, dollars, fr)

def klass(name):   # an instance's purpose, from its name: gate*, perf*/pool*, mega*/train*, else general
    n = name[4:] if name.startswith("nwc-") else name
    if n.startswith("gate"): return "gate"
    if n.startswith(("perf", "pool")): return "perf"
    if n.startswith(("mega", "train")): return "mega-train"
    return "general"

def spend(rate=None, cls=None, name=None):
    """spend [RATE [CLASS [NAME]]]: the live $/h of the nwc-* instances by purpose (running or loading, and stopped
    bid ones, which still pay their disk, at their rate) and the credit; with RATE, exit 1 if the class's live rate +
    its approvals of the last 5 minutes + RATE pass its cap, or all classes' pass the total (caps()), else record it
    (PODS/spend.ledger "EPOCH RATE CLASS NAME", under PODS/spend.lock)."""
    import fcntl
    lk = open(os.path.join(PODS, "spend.lock"), "w"); fcntl.flock(lk, fcntl.LOCK_EX)
    ins = instances()
    live = {}
    for i in ins:
        k = klass(i["label"]); live[k] = live.get(k, 0) + (i.get("dph_total") or 0)
    names = {i["label"] for i in ins}
    L = os.path.join(PODS, "spend.ledger"); now = int(time.time()); keep = []
    for ln in (open(L).read().splitlines() if os.path.exists(L) else []):
        p = ln.split()
        if len(p) >= 3 and int(p[0]) > now - 300 and (len(p) < 4 or p[3] not in names): keep.append(ln)
    pend = {}
    for l in keep:
        p = l.split(); pend[p[2]] = pend.get(p[2], 0) + float(p[1])
    c = caps(); credit = call("GET", "users/current/").get("credit", 0)
    ph, bspent, bd, bfr = budget(credit)
    tl, tp = sum(live.values()), sum(pend.values())
    print("vast spend: " + ", ".join(f"{k} ${live.get(k, 0):.3f}+{pend.get(k, 0):.3f}/{c.get(k, c['general']):.2f}"
                                     for k in ("gate", "perf", "mega-train", "general")) +
          f"; total ${tl:.3f}+{tp:.3f}/{c['total']:.2f} $/h; credit ${credit:.2f}"
          + (f"; budget {ph} ${bspent:.2f} of ${bd:.0f} ({bfr * 100:.0f} %)" if bd else ""))
    if rate is None:
        open(L, "w").write("".join(l + "\n" for l in keep)); return 0
    cls = cls or (klass(name) if name else "general")
    if cls not in c: cls = "general"
    ok = (live.get(cls, 0) + pend.get(cls, 0) + rate <= c[cls]) and tl + tp + rate <= c["total"] and credit > 5 \
        and (bfr < 1.0 or cls == "gate")
    if ok and os.environ.get("VAST_SPEND_DRY") != "1": keep.append(f"{now} {rate} {cls} {'nwc-' + name if name else ''}".strip())
    open(L, "w").write("".join(l + "\n" for l in keep))
    if not ok: print(f"vast spend: over the {cls} cap or the total, under $5 of credit, or the {ph} budget spent: +{rate:.3f}"); return 1
    return 0

def main(a):
    if not a: print(__doc__); return 2
    c, r = a[0], a[1:]
    bid = "--ondemand" not in r
    if c == "search":
        n = int(r[r.index("--n") + 1]) if "--n" in r else 20
        os_ = search(bid)
        if "--json" in r: json.dump(os_[:n], sys.stdout)
        else:
            for o in os_[:n]: print(line(o))
        return 0
    if c == "deploy":
        m = float(r[r.index("--maxdph") + 1]) if "--maxdph" in r else (float(os.environ["VAST_MAXDPH"]) if os.environ.get("VAST_MAXDPH") else None)
        return deploy(r[0], bid, m)
    if c == "status": status(); return 0
    if c == "sweep": sweep(int(r[0]) if r else 600); return 0
    if c == "terminate": return terminate(r[0])
    if c == "rebid":   # NAME FACTOR MAX: an interruptible instance's bid times FACTOR, at most MAX $/h and within the cap
        i = find(r[0])
        if not i or not i.get("is_bid"): return 1
        cur = i.get("dph_base") or i.get("min_bid") or 0
        p = round(min(cur * float(r[1]), float(r[2])), 4)
        if p <= cur: print("vast: the bid is at its maximum"); return 1
        if spend(p - cur, klass(i["label"]), None): return 1
        call("PUT", f"instances/bid_price/{i['id']}/", {"client_id": "me", "price": p}); print(f"vast: nwc-{r[0]} bid {cur} -> {p}"); return 0
    if c == "stop":   # (an outbid's effect, to test preemption: the instance stopped, its disk kept)
        i = find(r[0]); call("PUT", f"instances/{i['id']}/", {"state": "stopped"}); print(f"vast: nwc-{r[0]} stopped"); return 0
    if c == "start":
        i = find(r[0]); call("PUT", f"instances/{i['id']}/", {"state": "running"}); print(f"vast: nwc-{r[0]} started"); return 0
    if c == "spend": return spend(float(r[0]) if r else None, r[1] if len(r) > 1 else None, r[2] if len(r) > 2 else None)
    print(__doc__); return 2

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
