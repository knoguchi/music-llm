"""長さごとに、旋律(ソプラノ)の並びが同じ曲の中でまた現れる割合を測る。使い方: python -m archive.chorale.eval_scales [モデル ...]

ドレミの段数の上下で比べるので、別の高さに移った形(ゼクエンツ)も同じとみなす。
偶然の分は、同じ並びが別の曲に現れる割合(「他曲」)で見る。同音の連打だけの並びは数えない。
"""
import json, random, sys
import torch
from archive.chorale.eval_form import load, ROOT, sample

LENS = (3, 4, 6, 8, 12, 16)
DEG = [0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6]


def tune(voices):
    return [None if v[3] is None else 7 * (v[3][0] // 12) + DEG[v[3][0] % 12] for v in voices]


def grams(t, n):
    out = []
    for i in range(len(t) - n + 1):
        w = t[i:i + n]
        if None in w or len(set(w)) == 1:
            continue
        out.append((i, tuple(b - a for a, b in zip(w, w[1:]))))
    return out


def recur(tunes):
    rng, rows = random.Random(0), []
    for n in LENS:
        G = [grams(t, n) for t in tunes]
        own = oth = tot = 0
        for k, g in enumerate(G):
            pos = {}
            for i, w in g:
                pos.setdefault(w, []).append(i)
            j = rng.choice([x for x in range(len(G)) if x != k])
            other = {w for _, w in G[j]}
            for i, w in g:
                tot += 1
                own += any(abs(i - q) >= n for q in pos[w]); oth += w in other
        rows.append(f"{n}拍 {100 * own / max(tot, 1):.0f}%({100 * oth / max(tot, 1):.0f})")
    return "  ".join(rows)


if __name__ == "__main__":
    songs = json.load(open(ROOT + "/data/chorales_beats.json"))
    print("同じ曲の中でまた現れる割合 (かっこは他曲)")
    print("バッハ 反復を開く前:", recur([tune(s["voices"]) for s in songs]))
    print("バッハ 反復を開いた後:", recur([tune([s["voices"][i] for i in s["play"]]) for s in songs]))
    for p in sys.argv[1:]:
        ck, c, m = load(p); torch.manual_seed(0)
        gen = [s for k in (True, False) for s in sample(m, c, 48, k)]
        print(p, ":", recur([tune(s["voices"]) for s in gen]), flush=True)
