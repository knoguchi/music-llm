"""ブランデンブルクの急速楽章で、冒頭主題が全合奏で戻る場所を探し、その前後の声部数・密度・高さ・低音を並べる。"""
import collections, os, sys
from multiprocessing import Pool
import numpy as np
D = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/data/bach/humdrum-bach-brandenburg/kern/"


def one(name):
    from music21 import converter
    s = converter.parse(D + name + ".krn")
    P = []
    for p in s.parts:                                     # 高い順
        v = [(round(float(n.offset) * 24), round(float(n.quarterLength) * 24), max(q.midi for q in n.pitches)) for n in p.stripTies().flatten().notes if n.quarterLength]
        if v: P.append(sorted(v))
    bar = round(s.recurse().getElementsByClass("TimeSignature")[0].barDuration.quarterLength * 24)
    first = round(float(next(iter(s.parts[0].getElementsByClass("Measure"))).quarterLength) * 24)
    off = first % bar
    N = (max(v[-1][0] + v[-1][1] for v in P) - off) // bar + 1
    rows = []
    for b in range(N):
        a0, a1 = off + b * bar, off + (b + 1) * bar
        in_ = [[n for n in v if a0 <= n[0] < a1] for v in P]
        snd = np.mean([sum(min(a1, n[0] + n[1]) - max(a0, n[0]) for n in v if n[0] < a1 and n[0] + n[1] > a0) / bar for v in P])
        ons = {n[0] for v in in_ for n in v}
        low = in_[-1]
        rows.append((snd, sum(map(len, in_)) / (bar / 24), len(ons) / (bar / 6), max((n[2] for v in in_ for n in v), default=0),
                     collections.Counter(n[2] % 12 for n in low).most_common(1)[0][1] / len(low) if low else 0, sum(n[1] <= 12 for n in low) / max(1, len(low))))
    # 冒頭主題: 各上声の最初の8音の動きとリズム
    ret = set()
    for v in P[:-1]:
        if v[0][0] > 2 * bar: continue
        w = v[:8]; key = [(b[2] - a[2], b[0] - a[0]) for a, b in zip(w, w[1:])]
        if len({k[0] for k in key}) < 3: continue
        for u in P[:-1]:
            for i in range(len(u) - 7):
                if [(b[2] - a[2], b[0] - a[0]) for a, b in zip(u[i:i + 8], u[i + 1:i + 8])] == key:
                    b = round((u[i][0] - off) / bar)
                    if 0 <= b < N: ret.add(b)
    rows = np.array(rows)
    full = [b for b in sorted(ret) if b >= 6 and b + 1 < N and rows[b:b + 2, 0].mean() >= 0.7 and rows[b, 0] > rows[b - 2:b, 0].mean() + 0.1]
    return name, N, sorted(ret), full, rows


if __name__ == "__main__":
    with Pool(6) as p:
        R = p.map(one, ["bwv1046a", "bwv1047a", "bwv1048a", "bwv1049a", "bwv1050a", "bwv1051a", "bwv1047c", "bwv1049c"])
    W = []
    for name, N, ret, full, rows in R:
        print(name, N, "小節 主題の回帰", ret[:24], "全合奏での回帰", full, "平均 1拍%.1f音 刻みの埋まり%.0f%% 低音が1/8以下%.0f%%" % (rows[:, 1].mean(), 100 * rows[:, 2].mean(), 100 * rows[:, 5].mean()))
        W += [rows[b - 6:b + 2] for b in full]
    if W:
        m = np.mean(W, 0)
        print(len(W), "か所の平均 (回帰の6小節前から回帰の次の小節まで)")
        for k, n in enumerate(("鳴っている声部の割合%", "1拍の音数", "1/16の埋まり%", "最高音", "低音が同じ音に留まる%")):
            f = 100 if k in (0, 2, 4) else 1
            print(f"  {n:14}", " ".join(f"{f * x:6.1f}" for x in m[:, k]))
