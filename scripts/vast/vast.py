#!/usr/bin/env python3
"""scripts/vast/vast.py CMD ...: the vast.ai backend of the pod scripts (scripts/vast/*.sh, installed into PODS=/data/nwc-vast).

  search [--bid] [--n N] [--json]   offers that pass the filters below, cheapest first
  deploy NAME [--bid|--ondemand] [--maxdph X]   rent the cheapest offer (interruptible by default), wait for ssh
  status                             every nwc-* instance: name id status gpu $/h ssh-address [bid] (writes PODS/NAME/ssh)
  terminate NAME                     destroy instance nwc-NAME
  rebid NAME FACTOR MAX              raise an interruptible instance's bid (train.sh, while it is outbid)
  stop NAME / start NAME             stop an instance (its disk kept: what an outbid does) / start it again
  sweep [GRACE]                      destroy the nwc-* instances no live process owns (PODS/NAME/owner), GRACE s old
  spend                              $/h of every running nwc-* instance, and the account's credit

Ranking: VAST_JOB=light (default) by the hourly rate; heavy (data fetches, training streaming crops, checkpoint copies) by
rate + traffic cost + the rate over the download time at the host's measured speed (VAST_GB_IN 100, VAST_GB_OUT 10,
VAST_HOURS 4; hosts under VAST_MIN_DOWN Mbit/s, 200, left out).
Filters (env overrides): verified, reliability2 >= VAST_REL (0.95), inet up and down <= VAST_NET_TB ($3/TB), storage
<= VAST_STORAGE ($/GB/month, 0.30), GPU RAM >= VAST_GPU_GB (15.5), CPU cores >= VAST_CPUS (8), RAM >= VAST_RAM_GB (30),
disk >= VAST_DISK (100 GB), sm_120 first (compute_cap 1200; VAST_CC=any for every Blackwell/Ada/Ampere card), driver
CUDA >= 12.8. The key is ~/vastai (never printed). Image: VAST_IMAGE, default the pod image deploy.sh names (mcc rootfs).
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
    q = {"rentable": {"eq": True}, "rented": {"eq": False}, "verified": {"eq": True}, "num_gpus": {"eq": 1},
         "reliability2": {"gte": env("VAST_REL", 0.95)},
         "inet_down_cost": {"lte": env("VAST_NET_TB", 3.0) / 1000}, "inet_up_cost": {"lte": env("VAST_NET_TB", 3.0) / 1000},
         "gpu_ram": {"gte": env("VAST_GPU_GB", 15.5) * 1024}, "cpu_cores_effective": {"gte": env("VAST_CPUS", 8)},
         "cpu_ram": {"gte": env("VAST_RAM_GB", 30) * 1024}, "disk_space": {"gte": env("VAST_DISK", 100)},
         "cuda_max_good": {"gte": 12.8}, "type": "bid" if bid else "on-demand",
         "order": [["dph_total", "asc"]], "limit": n}
    cc = os.environ.get("VAST_CC", "1200")
    if cc != "any": q["compute_cap"] = {"eq": int(cc)}
    offers = call("POST", "bundles/", q).get("offers", [])
    out = []
    for o in offers:
        if (o.get("storage_cost") or 0) > env("VAST_STORAGE", 0.30): continue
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
        # (the score: the hourly rate plus the job's traffic - GB in and out over its hours at the host's $/GB - plus the
        # rate over the time its downloads take at the host's measured speed: a heavy job, VAST_JOB=heavy, picks the
        # nearly free bandwidth hosts; a light one only filters at the $/TB cap)
        gi, go, hrs = traffic()
        down = max(o.get("inet_down") or 1, 1)   # Mbit/s
        fetch_h = gi * 8000 / down / 3600
        o["_score"] = o["_rate"] + (gi * (o.get("inet_down_cost") or 0) + go * (o.get("inet_up_cost") or 0)) / hrs \
                      + o["_rate"] * fetch_h / hrs
        if gi and down < env("VAST_MIN_DOWN", 200): continue
        out.append(o)
    out.sort(key=lambda o: o["_score"])
    return out

def traffic():   # (GB in, GB out, hours) of the job: VAST_JOB light (none) or heavy (100 GB in, 10 out, over 4 h), or VAST_GB_IN/OUT, VAST_HOURS
    heavy = os.environ.get("VAST_JOB", "light") == "heavy"
    return (env("VAST_GB_IN", 100.0 if heavy else 0.0), env("VAST_GB_OUT", 10.0 if heavy else 0.0), max(env("VAST_HOURS", 4.0), 0.1))

def line(o):
    return (f'{o["id"]:>9} {o["gpu_name"]:<16} cc{o.get("compute_cap")} {o["gpu_ram"]/1024:4.1f}GB ${o["_rate"]:.3f}/h '
            f'score{o["_score"]:.3f} '
            f'net${o.get("inet_down_cost",0)*1000:.2f}/{o.get("inet_up_cost",0)*1000:.2f}TB dn{o.get("inet_down",0):.0f}Mb '
            f'cpu{o.get("cpu_cores_effective",0):.0f} ram{o.get("cpu_ram",0)/1024:.0f}G disk{o.get("disk_space",0):.0f}G '
            f'${o.get("storage_cost",0):.2f}/GB/mo rel{o.get("reliability2",0):.3f} {o.get("geolocation","")}')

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
    mine = {i.get("machine_id") for i in instances()}
    for o in search(bid):
        if o.get("machine_id") in mine: continue
        if maxdph is not None and o["_rate"] > maxdph: break
        tried += 1
        if tried > 4: break
        if os.environ.get("VAST_NOSPEND") != "1" and spend(o["_rate"], "gate" if name.startswith("gate") else "general", name):
            raise SystemExit("vast: over the spend cap")
        body = {"client_id": "me", "image": image, "disk": env("VAST_DISK", 100), "label": "nwc-" + name,
                "runtype": "args", "env": {"PUBLIC_KEY": pk, "-p 22:22": "1"}}
        if bid: body["price"] = o["_price"]
        r = call("PUT", f"asks/{o['id']}/", body)
        if not r.get("success") or not r.get("new_contract"):
            print(f"vast: offer {o['id']} refused: {str(r)[:200]}", file=sys.stderr); continue
        open(os.path.join(d, "owner"), "w").write(f'{os.environ.get("VAST_OWNER") or os.getppid()}\n')
        json.dump({"id": r["new_contract"], "offer": o["id"], "rate": o["_rate"], "bid": bid, "image": image,
                   "t": int(time.time())}, open(os.path.join(d, "create.json"), "w"))
        print(f"vast: nwc-{name} = instance {r['new_contract']} on offer {o['id']}: {line(o)}")
        if os.environ.get("NOWAIT"): return 0
        if wait_ssh(name, r["new_contract"], int(os.environ.get("DEPLOYWAIT", 600))): return 0
        print(f"vast: nwc-{name} did not come up: destroyed, next offer", file=sys.stderr)
        call("DELETE", f"instances/{r['new_contract']}/")
    raise SystemExit("vast: no offer came up" if tried else "vast: no offer passes the filters" + (f" under ${maxdph}/h" if maxdph else ""))

def wait_ssh(name, iid, secs):
    t0 = time.time(); f = os.path.join(PODS, name, "ssh")
    while time.time() - t0 < secs:
        status(quiet=True)
        if os.path.exists(f) and os.system(f"sh {f} 'echo up' 2>/dev/null | grep -q up") == 0:
            print(f"vast: nwc-{name} ssh up in {time.time() - t0:.0f} s"); return True
        i = next((x for x in instances() if x["id"] == iid), None)
        if i is None: return False
        if (i.get("status_msg") or "").lower().startswith("error"):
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

def spend(rate=None, cls="general", name=None):
    """spend [RATE [CLASS [NAME]]]: the live $/h of nwc-* instances (running, or loading: billed from the start), and the
    credit; with RATE, exit 1 if the live rate + the rentals approved in the last 5 minutes + RATE pass the cap, else record
    RATE as approved (PODS/spend.ledger "EPOCH RATE CLASS NAME", under PODS/spend.lock: six rentals in one minute once all saw
    the same live rate). Caps: VAST_CAP for everything ($2.50/h), VAST_GATECAP for the gate class (nwc-gate*, $1.50/h)."""
    import fcntl
    lk = open(os.path.join(PODS, "spend.lock"), "w"); fcntl.flock(lk, fcntl.LOCK_EX)
    ins = instances()
    up = [i for i in ins if i.get("actual_status") in ("running", "loading", "created") or i.get("intended_status") == "running"]
    live = sum(i.get("dph_total", 0) for i in up)
    live_gate = sum(i.get("dph_total", 0) for i in up if i["label"].startswith("nwc-gate"))
    names = {i["label"] for i in ins}
    L = os.path.join(PODS, "spend.ledger"); now = int(time.time()); keep = []
    for ln in (open(L).read().splitlines() if os.path.exists(L) else []):
        p = ln.split()
        if len(p) >= 3 and int(p[0]) > now - 300 and (len(p) < 4 or p[3] not in names): keep.append(ln)
    pend = sum(float(l.split()[1]) for l in keep)
    pend_gate = sum(float(l.split()[1]) for l in keep if l.split()[2] == "gate")
    cap, gcap = env("VAST_CAP", 2.50), env("VAST_GATECAP", 1.50)
    credit = call("GET", "users/current/").get("credit", 0)
    print(f"vast spend: live ${live:.3f}/h (gates ${live_gate:.3f}) + ${pend:.3f}/h approved in the last 5 min; caps "
          f"${cap:.2f}/h, gates ${gcap:.2f}/h; credit ${credit:.2f}")
    if rate is None:
        open(L, "w").write("".join(l + "\n" for l in keep)); return 0
    ok = live + pend + rate <= cap and (cls != "gate" or live_gate + pend_gate + rate <= gcap) and credit > 5
    if ok and os.environ.get("VAST_SPEND_DRY") != "1": keep.append(f"{now} {rate} {cls} {'nwc-' + name if name else ''}".strip())
    open(L, "w").write("".join(l + "\n" for l in keep))
    if not ok: print(f"vast spend: over the cap (or under $5 of credit): {live:.3f} + {pend:.3f} + {rate:.3f}"); return 1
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
        if spend(p - cur, "general", None): return 1
        call("PUT", f"instances/bid_price/{i['id']}/", {"client_id": "me", "price": p}); print(f"vast: nwc-{r[0]} bid {cur} -> {p}"); return 0
    if c == "stop":   # (an outbid's effect, to test preemption: the instance stopped, its disk kept)
        i = find(r[0]); call("PUT", f"instances/{i['id']}/", {"state": "stopped"}); print(f"vast: nwc-{r[0]} stopped"); return 0
    if c == "start":
        i = find(r[0]); call("PUT", f"instances/{i['id']}/", {"state": "running"}); print(f"vast: nwc-{r[0]} started"); return 0
    if c == "spend": return spend(float(r[0]) if r else None, r[1] if len(r) > 1 else "general", r[2] if len(r) > 2 else None)
    print(__doc__); return 2

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
