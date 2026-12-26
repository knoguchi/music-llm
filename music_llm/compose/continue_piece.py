"""手元の楽譜(PDMXのMIDI)の冒頭を渡し、続きを書かせる。

使い方: python -m music_llm.compose.continue_piece モデル 出力名 温度 ID:小節数:四分音符のテンポ ...
"""
import sys, tarfile
import numpy as np, torch
from symusic import Score
from music_llm.data.corpus import ROOT, G, encode, decode
from music_llm.compose.sample import load, write, midi, render

model, name, temp = sys.argv[1], sys.argv[2], float(sys.argv[3])
want = {a.split(":")[0]: (i, int(a.split(":")[1]), int(a.split(":")[2])) for i, a in enumerate(sys.argv[4:])}
got = {}
with tarfile.open(ROOT + "/data/pdmx/mid.tar.gz", "r|gz") as t:
    for m in t:
        k = m.name.split("/")[-1].removesuffix(".mid")
        if k in want:
            got[k] = t.extractfile(m).read()
            if len(got) == len(want): break
net, _ = load(model); torch.manual_seed(0)
for k, (i, n, bpm) in want.items():
    s = Score.from_midi(got[k]); q = s.ticks_per_quarter
    ns = [(x.start, x.end, x.pitch) for tr in s.tracks if not tr.is_drum for x in tr.notes if 21 <= x.pitch <= 108 and x.end > x.start]
    sig = [(x.time, 4 * G * x.numerator // x.denominator) for x in s.time_signatures]
    long = [x.time for x in s.time_signatures if 4 * G * x.numerator // x.denominator > 96]   # 自由な長い小節(カデンツァ)の手前まで
    if long:
        ns = [(a, min(e, long[0]), p) for a, e, p in ns if a < long[0]]; sig = [x for x in sig if x[0] < long[0]]
    ids, count = encode(ns, sig, q)
    b = [j for j, x in enumerate(ids) if x == 3]
    lens, t, j, S = [], 0, 0, [(round(a * G / q), l) for a, l in sig] or [(0, 48)]   # 小節ごとの長さ
    for _ in range(count):
        while j + 1 < len(S) and S[j + 1][0] <= t: j += 1
        e = t + S[j][1]
        if j + 1 < len(S) and t < S[j + 1][0] < e: e = S[j + 1][0]
        lens.append(e - t); t = e
    cut = b[n]
    out = write(net, [ids[:cut]], 2048 - cut, temp)[0]
    base = f"{ROOT}/out/{name}_{i:02d}"
    midi(out, base + ".mid", bpm, lens[:n]); render(base)
    gen, _ = decode(out, lens[:n]); real, _ = decode(ids, lens); t0 = sum(lens[:n]); L = max(set(lens), key=lens.count)
    R = {(a, p) for a, _, p in real}; row = []
    for c in range(t0, max(x[0] for x in gen) + 1, 8 * L):
        w = [(a, p) for a, _, p in gen if c <= a < c + 8 * L]
        if w: row.append(f"{100 * sum(x in R for x in w) / len(w):.0f}")
    print(i, f"渡した{n}小節={t0 / G * 60 / bpm:.0f}秒 {cut}トークン 全{out.count(3)}小節 {'終止まで' if out[-1] == 2 else '途中'} 冒頭の小節の長さ{lens[:3]} 続きが本物と同じ音(8小節ごと%) {' '.join(row)}", flush=True)
