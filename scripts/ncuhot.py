#!/usr/bin/env python3
# scripts/ncuhot.py CSV [N]: from ncu's per-instruction page (--page source --csv --print-source sass, scripts/ncuq.sh's
# OUT.sass.csv), the stall samples by opcode and the N instructions (15) with the most.
# scripts/ncuhot.py CSV --op OP: for each OP instruction with samples, how far back the writer of each source register is
# (and its opcode), and the samples by writer kind and distance (<20, <60, 60+ instructions).
# (a031's hot.py / hot2.py, 2026-12-11. A tool, not part of the build.)
import csv, re, sys
from collections import Counter

rows = list(csv.reader(open(sys.argv[1])))[2:]
PRED = r'^@!?U?P\w+\s+'


def samples(r):
    return int(r[3]) if len(r) > 3 and r[3].isdigit() else None


def hot(n):
    tot = sum(samples(r) or 0 for r in rows)
    print('not-issued samples', tot)
    cls = Counter()
    for r in rows:
        if samples(r) is not None:
            cls[re.sub(PRED, '', r[1].strip()).split(' ')[0].split('.')[0]] += samples(r)
    print('by opcode:', cls.most_common(10))
    by = sorted(((samples(r), i) for i, r in enumerate(rows) if samples(r) is not None), reverse=True)
    for s, i in by[:n]:
        print('%6d %5.1f%% %s  %s' % (s, 100 * s / max(tot, 1), rows[i][0], rows[i][1][:70]))


def producers(op):
    wr, out = {}, []
    for i, r in enumerate(rows):
        if len(r) < 4:
            continue
        t = re.sub(PRED, '', r[1].strip())
        m = re.match(r'([A-Z][A-Z0-9_.]*)\s*(.*?)\s*;?$', t)
        if not m:
            continue
        o, args = m.group(1), [a.strip() for a in m.group(2).split(',')]
        if o.split('.')[0] == op and samples(r) is not None:
            src = []
            for a in args[1:]:
                a = a.split('.')[0].lstrip('-|')
                if a in wr:
                    src.append('%s@%d(%s)' % (a, i - wr[a][0], wr[a][1]))
            out.append((samples(r), i, t[:40], ' '.join(src)))
        if args and re.match(r'R\d+$', args[0].split('.')[0]) and not o.startswith(('ST', 'HMMA')) or o.startswith('HMMA'):
            if args:
                wr[args[0].split('.')[0]] = (i, o.split('.')[0])
    out.sort(reverse=True)
    for s in out[:14]:
        print('%7d %5d %-40s %s' % s)
    c = Counter()
    for s, i, t, src in out:
        for x in src.split():
            k = x.split('(')[1][:-1]
            d = int(x.split('@')[1].split('(')[0])
            c[(k, '<20' if d < 20 else '<60' if d < 60 else '60+')] += s
    print(c.most_common(10))


if len(sys.argv) > 3 and sys.argv[2] == '--op':
    producers(sys.argv[3])
else:
    hot(int(sys.argv[2]) if len(sys.argv) > 2 else 15)
