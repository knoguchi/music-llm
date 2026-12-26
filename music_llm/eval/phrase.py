"""渡したフレーズが曲に出てくる割合を、検証曲のフレーズ16本ずつで測る。"""
import sys, collections
import numpy as np, torch
from music_llm.compose.from_phrase import *
from music_llm.data.corpus import decode, bar_length

def blen(s):
    b, c = [], None
    for x in map(int, s):
        if x == 3: c = []; b.append(c)
        elif c is not None and POS0 <= x < NOTE0: c.append(x - POS0)
    return bar_length([-(-(k[-1] + 1) // G) * G for k in b if k])

def score(ph, song, L):
    a = attacks(ph, L); top = {}
    for t, p in a: top[t] = max(p, top.get(t, 0))
    q = sorted(top.items()); s = attacks(song, None); h = set(s); t0, p0 = q[0]
    return max((sum((t + x - t0, y + p - p0) in h for x, y in q) / len(q) for t, p in s), default=0)

if __name__ == "__main__":
    model, kind = sys.argv[1], sys.argv[2]                         # kind: m 旋律だけ / f 全声部
    d = Data(ROOT + "/data/pdmx/tokens.npz"); rng = np.random.default_rng(1); G_ = collections.defaultdict(dict)
    val = np.r_[d.val, d.bval]
    for _ in range(12000):
        i = int(rng.choice(val)); s = d.song(i); n = (s == 3).sum(); k = int(rng.integers(2, 5))
        if n < k + 4: continue
        p = bars(s, int(rng.integers(0, min(n - k - 1, 40))), k, kind == "m")
        if 10 <= sum(x >= NOTE0 and x % 2 == 1 for x in p) <= 60: G_[len(p)].setdefault(i, p)
    g = max(G_.values(), key=len); it = list(g.items())[:16]
    L = [blen(d.song(i)) for i, _ in it]
    print("フレーズの長さ", len(it[0][1]), "本数", len(it))
    print("検算: 元の曲での一致", np.round([score(p, d.song(i), l) for (i, p), l in zip(it, L)], 2).tolist())
    m, _ = load(model); torch.manual_seed(0)
    if model.startswith("gpt_around"):
        R = around(m, [p for _, p in it], 1700, 1.0); S = [s for s, _ in R]
        print("フレーズの小節 / 全小節", [f"{k}/{s.count(3)}" for s, k in R], "終止まで", sum(2 in s for s in S), "前も書けた", sum(1 in s for s in S))
    else:
        S = [o[len(it[0][1]) + 2:] for o in write(m, [[PHRASE, *p, SEP, 1] for _, p in it], 1600, 1.0)]
    r = np.array([[score(p, s, l) for s in S] for (_, p), l in zip(it, L)]); own = np.diag(r); oth = r[~np.eye(len(r), dtype=bool)]
    print("自分の曲での一致", np.round(own, 2).tolist()); print(f"8割以上そろう曲: 渡したフレーズ {100 * (own >= .8).mean():.0f}%  別のフレーズ {100 * (oth >= .8).mean():.0f}%  平均 {own.mean():.2f} 対 {oth.mean():.2f}")
