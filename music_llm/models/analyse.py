"""楽譜を読んで和声(今の調・度数・転回・借用)を答える分析器。半拍ごとに答える。

使い方: python -m music_llm.models.analyse train ステップ数 | python -m music_llm.models.analyse label
"""
import collections, math, pickle, sys, zlib
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from music_llm.data.corpus import ROOT, NOTE0, G, decode
STEP, DEV, WIN = .5, "cuda", 512
HEADS = ("調", "度数", "転回", "借用")


def frames(bars):
    """[(小節の長さ, [(開始, 長さ, 音高)])] (4分音符単位) → 半拍ごとの特徴 (音名の長さ12, いちばん低い音12, 打鍵12, 小節内の位置8)、小節の頭の番号"""
    T = [max(1, round(L / STEP)) for L, _ in bars]; off = np.r_[0, np.cumsum(T)]; n = int(off[-1]); X = np.zeros((n, 44), np.float32); low = np.full(n, 999)
    for b, (L, ns) in enumerate(bars):
        for o, d, p in ns:
            a = off[b] + o / STEP; z = min(n, a + max(d, .05) / STEP); i = int(a + 1e-6)
            if i >= n: continue
            X[i, 24 + p % 12] = 1
            for t in range(i, min(n, int(math.ceil(z - 1e-6)))):
                X[t, p % 12] += min(z, t + 1) - max(a, t)
                if p < low[t]: low[t] = p
        for t in range(T[b]):
            q = off[b] + t; X[q, 36] = t == 0; X[q, 37] = (t * STEP) % 1 == 0; X[q, 38] = t == T[b] - 1; X[q, 39] = t / 8; X[q, 40] = L / 4
    X[:, :12] = np.log1p(X[:, :12])
    for t in range(n):
        if low[t] < 999: X[t, 12 + low[t] % 12] = 1
    return X, off


def shift(X, k):
    Y = X.copy()
    for a in (0, 12, 24): Y[:, a:a + 12] = np.roll(X[:, a:a + 12], k, 1)
    return Y


class Net(nn.Module):
    def __init__(self, sizes, d=256, layers=6):
        super().__init__(); self.sizes = sizes; self.inp = nn.Linear(44, d); self.pos = nn.Embedding(WIN, d); e = nn.TransformerEncoderLayer(d, 8, 4 * d, .2, "gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(e, layers, enable_nested_tensor=False); self.conv = nn.Conv1d(d, d, 5, padding=2); self.out = nn.Linear(d, sum(sizes))

    def forward(self, x, mask):
        h = self.inp(x); h = h + self.conv(h.transpose(1, 2)).transpose(1, 2) + self.pos.weight[:x.shape[1]]
        return self.out(self.enc(h, src_key_padding_mask=mask)).split(self.sizes, -1)


def dataset():
    R = pickle.load(open(ROOT + "/data/harmony/pairs.pkl", "rb")); C = [collections.Counter() for _ in range(3)]
    parts = lambda c: (c[0], next((w for w in c[1:] if w.startswith("fig")), "-"), next((w for w in c[1:] if w.startswith("/")), "-"))
    for _, bars, *_ in R.values():
        for _, _, ev in bars:
            for _, _, c in ev:
                for k, w in enumerate(parts(c)): C[k][w] += 1
    V = [["?"] + [w for w, n in c.most_common() if n >= 15] for c in C]; ix = [{w: i for i, w in enumerate(v)} for v in V]; D = {}
    for f, (home, bars, *_) in R.items():
        X, off = frames([(L, ns) for L, ns, _ in bars]); Y = np.full((len(X), 4), -100, np.int64); cur = None
        for b, (L, _, ev) in enumerate(bars):
            E = sorted(ev, key=lambda e: e[0]); a = off[b]
            for q, key, c in E:
                t = min(off[b + 1], off[b] + round(q / STEP))
                if cur is not None: Y[a:t] = cur
                w = parts(c); cur = [key[0] + 12 * (not key[1])] + [ix[k].get(w[k], 0) for k in range(3)]; a = t
            if cur is not None: Y[a:off[b + 1]] = cur
        D[f] = X, Y
    return D, V


def names(V): return [24] + [len(v) for v in V]


if __name__ == "__main__":
    torch.manual_seed(0); rng = np.random.default_rng(0)
    if sys.argv[1] == "train":
        D, V = dataset(); f = sorted(D); val = [x for x in f if zlib.crc32(x.encode()) % 8 == 0]; tr = [x for x in f if x not in set(val)]
        print("学習", len(tr), "曲 検証", len(val), "曲 半拍", sum(len(D[x][0]) for x in f), "種類", names(V), flush=True)
        m = Net(names(V)).to(DEV); o = torch.optim.AdamW(m.parameters(), 5e-4, weight_decay=.05); S = int(sys.argv[2]); w = np.array([min(len(D[x][0]), 2000) for x in tr], float) ** .7; w /= w.sum(); best = 0
        def batch(I):
            X = np.zeros((len(I), WIN, 44), np.float32); Y = np.full((len(I), WIN, 4), -100); M = np.ones((len(I), WIN), bool)
            for j, (x, y) in enumerate(I): X[j, :len(x)] = x; Y[j, :len(x)] = y; M[j, :len(x)] = False
            return torch.from_numpy(X).to(DEV), torch.from_numpy(Y).to(DEV), torch.from_numpy(M).to(DEV)
        def test():
            m.eval(); ok = np.zeros(6); n = 0; g = collections.defaultdict(lambda: [0, 0])
            for x in val:
                A, B = D[x]
                for a in range(0, len(A), WIN):
                    X, Y, M = batch([(A[a:a + WIN], B[a:a + WIN])])
                    with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16): P = [z.argmax(-1) for z in m(X, M)]
                    v = Y[..., 0] >= 0; h = [(P[k] == Y[..., k])[v] for k in range(4)]; al = h[0] & h[1] & h[3]; n += int(v.sum())
                    for k in range(4): ok[k] += int(h[k].sum())
                    ok[4] += int(al.sum()); ok[5] += int((al & h[2]).sum()); q = g[x.split("/")[1].split(",")[0]]; q[0] += int(al.sum()); q[1] += int(v.sum())
            m.train(); return ok / n, {k: f"{100 * a / b:.0f}%" for k, (a, b) in g.items()}
        for i in range(1, S + 1):
            I = []
            for x in rng.choice(len(tr), 32, p=w):
                A, B = D[tr[x]]; a = int(rng.integers(0, max(1, len(A) - WIN // 2))); k = int(rng.integers(12)); Y = B[a:a + WIN].copy(); v = Y[:, 0] >= 0; Y[v, 0] = (Y[v, 0] % 12 + k) % 12 + 12 * (Y[v, 0] // 12); I.append((shift(A[a:a + WIN], k), Y))
            X, Y, M = batch(I)
            for q in o.param_groups: q["lr"] = 5e-4 * min(i / 200, .02 + .98 * .5 * (1 + math.cos(math.pi * i / S)))
            with torch.autocast(DEV, dtype=torch.bfloat16): P = m(X, M)
            l = sum(F.cross_entropy(P[k].float().flatten(0, 1), Y[..., k].flatten(), label_smoothing=.05) for k in range(4)); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step()
            if i % 500 == 0 or i == S:
                a, g = test(); print(f"{i}/{S} 損失{l.item():.2f} " + " ".join(f"{k}{100 * v:.0f}%" for k, v in zip(HEADS + ("調と度数と借用", "全部"), a)), flush=True)
                if a[4] > best: best = a[4]; torch.save(dict(state=m.state_dict(), V=V), ROOT + "/analyse.pt"); bg = g
        print("作曲家ごと(調と度数と借用)", bg)
