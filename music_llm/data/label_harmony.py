"""分析器で全曲に和声を付ける。1拍(4分音符)ごとに 調・度数・転回・借用。結果は data/pdmx/harmony.npz

拍ごとに答えを出し、小節の番号と位置をつけて保存する。
"""
import collections, os, sys, time
import numpy as np, torch
from multiprocessing import Pool
from music_llm.data.corpus import ROOT, G, POS0, NOTE0, bar_length
from music_llm.models.analyse import Net, names, frames, WIN, DEV
if os.path.exists(ROOT + "/data/pdmx/all.npz"): _z = np.load(ROOT + "/data/pdmx/all.npz"); IDS, SIZE = _z["ids"], _z["size"]; OFF = np.r_[0, np.cumsum(SIZE)]


def feat(i):
    bars = _bars(IDS[OFF[i]:OFF[i + 1]]); X, off = frames(bars)
    return i, X, off, [l for l, _ in bars]


def _bars(ids):
    pos, bar, B = 0, -1, []; ev = []
    for x in ids.tolist():
        if x == 3: bar += 1; B.append(0)
        elif bar >= 0 and POS0 <= x < NOTE0: pos = x - POS0; ev.append((bar, pos, [])); B[bar] = pos
        elif x >= NOTE0 and ev: ev[-1][2].append(((x - NOTE0) // 2 + 21, (x - NOTE0) % 2))
    m = [-(-(b + 1) // G) * G for b in B]; L = bar_length(m); lens = [max(L, x) for x in m]; t0 = np.r_[0, np.cumsum(lens)]; out = [(l / G, []) for l in lens]; live = {}
    for b, q, ns in ev:
        t = int(t0[b]) + q; now = {}
        for p, a in ns: now[p] = live.pop(p) if not a and p in live else (b, q, t)
        for p, (i, o, s) in live.items(): out[i][1].append((o / G, (t - s) / G, p))
        live = now
    for p, (i, o, s) in live.items(): out[i][1].append((o / G, (int(t0[-1]) - s) / G, p))
    return out


@torch.no_grad()
def main(N):
    ck = torch.load(ROOT + "/analyse.pt", weights_only=True); V = ck["V"]; m = Net(names(V)).to(DEV); m.load_state_dict(ck["state"]); m.eval(); res = {}; Q = []; t = time.time()
    def flush(Q):
        L = max(len(x) for _, _, x in Q); X = np.zeros((len(Q), L, 44), np.float32); M = np.ones((len(Q), L), bool)
        for j, (_, _, x) in enumerate(Q): X[j, :len(x)] = x; M[j, :len(x)] = False
        with torch.autocast(DEV, dtype=torch.bfloat16): P = m(torch.from_numpy(X).to(DEV), torch.from_numpy(M).to(DEV))
        P = [p.float().log_softmax(-1).cpu().numpy() for p in P]
        for j, (i, a, x) in enumerate(Q): res.setdefault(i, {})[a] = [p[j, :len(x)] for p in P]
    done, meta = 0, {}; store = {}
    def finish(i):
        parts = [res[i][a] for a in sorted(res[i])]; P = [np.concatenate([q[k] for q in parts]) for k in range(4)]; off, lens = meta.pop(i); r = []
        for b, l in enumerate(lens):
            for q in range(0, max(1, int(np.ceil(l)))):                    # 1拍ぶん(半拍2つ)の答えを合わせる
                a = off[b] + 2 * q; z = min(off[b + 1], a + 2)
                if a < z: r.append((b, q, *[int(p[a:z].sum(0).argmax()) for p in P]))
        store[i] = np.array(r, np.int16); del res[i]
    with Pool(12) as pool:
        for i, X, off, lens in pool.imap(feat, range(N), chunksize=64):
            meta[i] = off, lens
            for a in range(0, len(X), WIN):
                Q.append((i, a, X[a:a + WIN]))
            if len(Q) >= 256:
                Q.sort(key=lambda q: len(q[2])); 
                for a in range(0, len(Q), 64): flush(Q[a:a + 64])
                Q = []
                for k in list(meta): finish(k)
    for a in range(0, len(Q), 64): flush(Q[a:a + 64])
    for k in list(meta): finish(k)
    R = [store[i] for i in range(N)]; np.savez(ROOT + "/data/pdmx/harmony.npz", rows=np.concatenate(R), size=np.array([len(r) for r in R]), V=np.array(["\t".join(v) for v in V])); print(N, "曲", sum(map(len, R)), "拍", f"{time.time() - t:.0f}秒")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else len(SIZE))
