#!/usr/bin/env python3
"""cpuuse.py [-i SECS] [-n N] [--json] [--min CORES]: who is using this machine's cores, right now.

Samples every process's CPU time (/proc/PID/stat utime+stime) over SECS (default 2) and sums it by session (the
process tree an ssh login, a nohup'd script or a tmux pane started), so a gate, a training job, an agent's build
or a compile pool shows as one line: cores used, the CPU weight of its group (what really ranks it: scripts/prio.sh; L: a
plain login's own group, 100, where nice changes nothing for the others), its lowest nice, processes, resident memory, and
its leader's working directory and command (the dir usually says whose: /data/isel/m3/..., /home/forrest/fast/mega/eff).
One summary line first: load, cores busy of total, memory available. Terse on purpose: for agents checking the
contention before a heavy CPU job (forlindesk2: 32 cores shared by recon, mega prep and every agent; CLAUDE.md asks
for <= 8 cores, by scripts/prio.sh bg). Linux only; no dependencies.
"""
import json, os, sys, time

def ticks():
    t = {}
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            with open(f"/proc/{p}/stat") as f:
                s = f.read()
        except OSError:
            continue
        r = s.rfind(")")
        f = s[r + 2:].split()
        # fields after the comm: state(0) ppid(1) pgrp(2) session(3) ... utime(11) stime(12) ... nice(16) ... rss(21)
        t[int(p)] = (int(f[11]) + int(f[12]), int(f[3]), int(f[16]), int(f[21]), s[s.find("(") + 1:r])
    return t

def weight(p):
    """the CPU weight of p's group (nice ranks only within it) and whether it is a plain login's"""
    try:
        with open(f"/proc/{p}/cgroup") as f:
            g = f.read().strip().split("::", 1)[1]
        with open(f"/sys/fs/cgroup{g}/cpu.weight") as f:
            return int(f.read()), "/session-" in g
    except (OSError, IndexError, ValueError):
        return 0, False

def leader(sid):
    cmd = cwd = "?"
    try:
        with open(f"/proc/{sid}/cmdline", "rb") as f:
            cmd = " ".join(f.read().replace(b"\0", b" ").decode(errors="replace").split()) or "?"
    except OSError:
        pass
    try:
        cwd = os.readlink(f"/proc/{sid}/cwd")
    except OSError:
        pass
    return cmd, cwd

def main(a):
    iv, n, js, mn = 2.0, 15, False, 0.05
    i = 0
    while i < len(a):
        if a[i] == "-i": iv = float(a[i + 1]); i += 1
        elif a[i] == "-n": n = int(a[i + 1]); i += 1
        elif a[i] == "--json": js = True
        elif a[i] == "--min": mn = float(a[i + 1]); i += 1
        else: print(__doc__.strip()); return 2
        i += 1
    hz, pg = os.sysconf("SC_CLK_TCK"), os.sysconf("SC_PAGE_SIZE")
    t0, w0 = ticks(), time.time()
    time.sleep(iv)
    t1, w1 = ticks(), time.time()
    el = w1 - w0
    g = {}
    for p, (c, sid, ni, rss, comm) in t1.items():
        d = c - t0[p][0] if p in t0 else 0
        e = g.setdefault(sid, {"cores": 0.0, "procs": 0, "rss_gb": 0.0, "nice": 99, "comms": {}, "pid": p, "pd": -1})
        e["cores"] += d / hz / el
        e["procs"] += 1
        e["rss_gb"] += rss * pg / 1e9
        e["nice"] = min(e["nice"], ni)
        e["comms"][comm] = e["comms"].get(comm, 0) + d
        if d > e["pd"]: e["pid"], e["pd"] = p, d
    rows = []
    for sid, e in g.items():
        if e["cores"] < mn:
            continue
        cmd, cwd = leader(sid)
        if cmd == "?" and cwd == "?": cmd, cwd = leader(e["pid"])   # (the leader gone: its busiest process)
        top = max(e["comms"], key=e["comms"].get)
        wt, login = weight(e["pid"])
        rows.append({"sid": sid, "cores": round(e["cores"], 2), "procs": e["procs"], "rss_gb": round(e["rss_gb"], 1),
                     "nice": e["nice"], "weight": wt, "login": login, "busiest": top, "cwd": cwd, "cmd": cmd[:160]})
    rows.sort(key=lambda r: -r["cores"])
    ncpu = os.cpu_count()
    busy = sum(r["cores"] for r in rows)
    la = os.getloadavg()
    ma = 0
    with open("/proc/meminfo") as f:
        for ln in f:
            if ln.startswith("MemAvailable:"):
                ma = int(ln.split()[1]) * 1024
    head = {"host": os.uname().nodename, "cores": ncpu, "busy": round(busy, 1), "load1": round(la[0], 1),
            "mem_avail_gb": round(ma / 1e9, 1), "interval_s": iv}
    if js:
        print(json.dumps({"summary": head, "sessions": rows[:n]}))
        return 0
    print(f"{head['host']}: {head['busy']:.1f} of {ncpu} cores busy, load {head['load1']}, {head['mem_avail_gb']} GB available ({iv:g} s sample)")
    print(f"{'cores':>6} {'weight':>6} {'nice':>4} {'procs':>5} {'rss GB':>7}  {'busiest':<15} cwd :: leader")
    for r in rows[:n]:
        print(f"{r['cores']:6.2f} {str(r['weight'] or '?') + ('L' if r['login'] else ''):>6} {r['nice']:4d} {r['procs']:5d} {r['rss_gb']:7.1f}  {r['busiest'][:15]:<15} {r['cwd']} :: {r['cmd'][:90]}")
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
