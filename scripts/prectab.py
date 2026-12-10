#!/usr/bin/env python3
"""scripts/prectab.py OUT [--inc [--any-device]]: scripts/preccal.sh's logs (OUT/NET-CFG/) as a markdown report (net, mode, choice, step ms at
f32 / bf16 / chosen, % of the roofline floor at the chosen precision, A/B deviation, the sites that stay f32 / bf16 and their
errors) or, with --inc, as src/prectab.inc's lines."""
import glob, os, re, sys

out = sys.argv[1]
inc = '--inc' in sys.argv
anydev = '--any-device' in sys.argv   # (--inc: lines naming no device, for every GPU)


def bench(n, c):
    """bench.md's summary rows: mode -> (step min ms, floor ms)"""
    r = {}
    try:
        s = open(f'{out}/{n}-{c}/bench.md').read()
    except OSError:
        return r
    for l in s.splitlines():
        f = [x.strip() for x in l.split('|')]
        if len(f) > 12 and f[1] == n and f[2] in ('train', 'infer'):
            try:
                r[f[2]] = (float(f[6].split('/')[0]), float(f[10]))
            except ValueError:
                pass
    return r


def searches(n):
    """the search's verbose log per mode: a list of blocks (signature, sites, choice, the chose line, the f32 line, sites)"""
    r = {}
    for e in glob.glob(f'{out}/{n}-search/netbench.*/{n}-*.err'):
        if e.endswith('.prof'):
            continue
        mode = os.path.basename(e)[len(n) + 1:-4]
        blocks, cur = [], None
        for l in open(e, errors='replace'):
            m = re.match(r'nwc prec: signature ([0-9a-f]+), (\d+) sites(?:, device ([0-9a-f]+))?', l)
            if m:
                cur = {'sig': m.group(1), 'ns': int(m.group(2)), 'device': m.group(3), 'sites': [], 'cands': []}
                continue
            if cur is None:
                continue
            m = re.match(r'nwc prec: site (\d+) (\S+)\s+(\S+)\s+err bf16 (\S+) fp8 (\S+) mx4 (\S+) -> (\S)( \(head\))?', l)
            if m:
                cur['sites'].append((m.group(2), m.group(3), float(m.group(4)), float(m.group(5)), float(m.group(6)), m.group(7), bool(m.group(8))))
                e = re.search(r'est fp8 (\S+) (\S+) (\S+) (\S+) mx4 (\S+) (\S+) (\S+) (\S+)', l)
                cur.setdefault('est', []).append((m.group(2), [float(x) for x in e.groups()]) if e else None)
            elif l.startswith('nwc prec: candidate'):
                cur['cands'].append(l.strip()[len('nwc prec: '):])
                m = re.match(r'nwc prec: candidate (\d) \S+ (\S+) ms, deviation ([0-9.e+-]+)', l)
                if m:
                    cur.setdefault('cd', {})[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
            elif re.match(r'nwc prec: \d+ sites', l):
                cur['head'] = l.strip()[len('nwc prec: '):]
            elif l.startswith('nwc prec: chose'):
                cur['chose'] = l.strip()[len('nwc prec: chose '):]
                m = re.search(r'deviation (\S+), search (\S+) s', l)
                cur['dev'], cur['secs'] = (float(m.group(1)), float(m.group(2))) if m else (None, None)
                if len(cur['sites']) == cur['ns']:
                    blocks.append(cur)
                cur = None
        r[mode] = blocks
    return r


nets = []
for d in sorted(glob.glob(f'{out}/*-search')):
    nets.append(os.path.basename(d)[:-len('-search')])
order = [l.split()[0] for l in open(f'{out}/times')] if os.path.exists(f'{out}/times') else []
nets.sort(key=lambda n: order.index(n) if n in order else 1e9)

if inc:
    for n in nets:
        for mode, blocks in sorted(searches(n).items()):
            seen = set()
            for b in blocks:
                if b['sig'] in seen:
                    continue
                seen.add(b['sig'])
                d = f' @{b["device"]}' if b.get('device') and b['device'] != '0' * 16 and not anydev else ''
                print(f'    "{n} {mode} {b["sig"]} {b["ns"]} ' + ''.join(s[5] for s in b['sites']) + d + '",')
    sys.exit(0)


def summary(s):
    k = {}
    for kind, _, _, _, _, c, _ in s:
        k.setdefault(kind, {}).setdefault(c, 0)
        k[kind][c] += 1
    name = {'f': 'f32', 'b': 'bf16', '8': 'fp8', '4': 'mx4'}
    return '; '.join(kind + ' ' + ', '.join(f'{name[c]} {v}' for c, v in sorted(cs.items(), key=lambda x: 'fb84'.index(x[0]))) for kind, cs in k.items())


print('| net | mode | sites | chosen | step ms f32 / bf16 / chosen | chosen vs bf16 | % of floor (chosen) | A/B deviation (bf16 candidate\'s) | search s |')
print('|---|---|---|---|---|---|---|---|---|')
notes = []
for n in nets:
    S, B, F = searches(n), bench(n, 'bf16'), bench(n, 'f32')
    C = bench(n, 'search')
    C.update(bench(n, 'floor'))   # (a later floor pass: the cached choice without pretraining's kernels in the profile)
    for mode in ('train', 'infer'):
        bl = S.get(mode, [])
        if not bl:
            print(f'| {n} | {mode} | | (no search) | {F.get(mode, ("-",))[0]} / {B.get(mode, ("-",))[0]} / {C.get(mode, ("-",))[0]} | | | | |')
            continue
        b = bl[-1]
        f, bb, c = F.get(mode, (None, None)), B.get(mode, (None, None)), C.get(mode, (None, None))
        fmt = lambda x: f'{x:.2f}' if x else '-'
        sp = f'x{bb[0] / c[0]:.2f}' if bb[0] and c[0] else ''
        pf = f'{100 * c[1] / c[0]:.0f}%' if c[0] and c[1] else ''
        b0 = b.get('cd', {}).get(0)
        print(f'| {n} | {mode} | {b["ns"]} | {summary(b["sites"])} | {fmt(f[0])} / {fmt(bb[0])} / {fmt(c[0])} | {sp} | {pf} | '
              + (f'{b["dev"]:.1e} ({b0[1]:.1e})' if b0 else f'{b["dev"]:.1e}') + f' | {b["secs"]:.0f} |')
        hi = [s for s in b['sites'] if s[5] in 'fb' and not s[6] and s[0] != 'weight' or (s[0] == 'weight' and s[5] in 'fb' and not s[6])]
        if hi:
            notes.append((n, mode, b, hi))
print()
cn = {4: 'mx4', 3: 'mx4 a / fp8 g', 1: 'fp8', 6: 'post-norm mx4', 2: 'fp8 bf16-w', 5: 'post-norm fp8', 0: 'bf16'}
print('Every candidate: A/B deviation (step ms), the limit 1e-2 (or twice f32 against its perturbed self)\n')
print('| net | mode | ' + ' | '.join(cn[c] for c in cn) + ' |')
print('|---|---|' + '---|' * len(cn))
est = {}
for n in nets:
    for mode, bl in sorted(searches(n).items()):
        if not bl:
            continue
        b = bl[-1]
        cd = b.get('cd', {})
        print(f'| {n} | {mode} | ' + ' | '.join(f'{cd[c][1]:.1e} ({cd[c][0]:.1f})' if c in cd else '-' for c in cn) + ' |')
        for x in b.get('est', []):
            if x and x[0] in ('act', 'sact'):
                est.setdefault(n, []).append(x[1])
print()
print('MX error estimates (activation sites, mean relative RMS): ceil scale / best of ceil, ceil-1 / 32-ch Hadamard / both\n')
print('| net | fp8 | mx4 |')
print('|---|---|---|')
for n, v in est.items():
    mean = [sum(x[i] for x in v) / len(v) for i in range(8)]
    print(f'| {n} | ' + ' / '.join(f'{x:.4f}' for x in mean[:4]) + ' | ' + ' / '.join(f'{x:.4f}' for x in mean[4:]) + ' |')
print()
for n, mode, b, hi in notes:
    print(f'**{n} {mode}**: {len(hi)} non-head sites at f32 / bf16. {b.get("head", "")}')
    for c in b['cands']:
        print(f'- {c}')
    for kind, sh, e1, e2, e4, c, _ in hi[:12]:
        print(f'  - {kind} {sh}: err bf16 {e1:.4f} fp8 {e2:.4f} mx4 {e4:.4f} -> {c}')
    print()
