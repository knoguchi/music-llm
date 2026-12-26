"""タグとフレーズから、骨格(小節の頭) → 中間(拍ごと) → 細部(全部の音) の順に曲を書くモデル。

骨格と中間は、曲をそのまま間引いたもの。音楽の規則は入れない。
  前半の課題: タグ [フレーズ] SKEL 骨格 MIDL 中間 END      曲全体を見渡す
  後半の課題: タグ [フレーズ] MIDL 中間 FULL 細部 END      中間に肉を付ける
フレーズ(旋律)が鳴り始める小節には、移調した形も含めて THEME を付ける。どこに置くかはモデルが骨格で決める。

使い方: python -m music_llm.models.form show | python -m music_llm.models.form train ステップ数 出力名
"""
import json, math, os, sys, time
import numpy as np
import torch, torch.nn.functional as F
from music_llm.data.corpus import ROOT, NOTE0, POS0, VOCAB
from music_llm.models.gpt import GPT, DEV, groups
from music_llm.models.phrase import melody

PHRASE, SEP, SKEL, MIDL, FULL, THEME, END = range(VOCAB, VOCAB + 7)
TAG0, LEN = VOCAB + 7, 4096
WORDS = json.load(open(os.path.dirname(os.path.abspath(__file__)) + "/vocab.json", encoding="utf-8"))      # 学習データが手元に無くても作曲できるように
if os.path.exists(ROOT + "/data/pdmx/tags.npz"): _z = np.load(ROOT + "/data/pdmx/tags.npz"); NAMES = _z["names"].tolist(); TAGS = _z["tags"].astype(np.int64)
else: NAMES = WORDS["tags"]; TAGS = np.zeros((0, 8), np.int64)
FIELDS = TAGS.shape[1]
SIZE = TAG0 + len(NAMES)


def split(ids):
    """小節ごとの [(位置, [音のID])]。"""
    out, x = [], [int(k) for k in ids]
    i, n = 0, len(x)
    while i < n:
        k = x[i]; i += 1
        if k == 3: out.append([])
        elif POS0 <= k < NOTE0 and out:
            j = i
            while j < n and NOTE0 <= x[j] < VOCAB: j += 1
            out[-1].append((k - POS0, x[i:j])); i = j
    return out


def thin(bars):
    """骨格と中間。その時刻に鳴っている音だけを残す。"""
    sk, md, live = [], [], []
    for b in bars:
        end = b[-1][0] if b else 0; i = 0; m = [3]; last = None
        for q in range(0, end + 1, 12):
            hit = False
            while i < len(b) and b[i][0] <= q:
                live = b[i][1]; hit = b[i][0] == q; i += 1
            now = live if hit else [k - (k - NOTE0) % 2 for k in live]   # いま打鍵したのでなければ伸ばし
            if q == 0: sk.append([3] + now)
            key = [k // 2 for k in now]
            if q == 0 or key != last or (hit and any((k - NOTE0) % 2 for k in now)): m += [POS0 + q] + now
            last = key
        for k in range(i, len(b)): live = b[k][1]
        md.append(m)
    return sk, md


def tune(bars, k, n, rng=None):
    """k小節目からn小節の旋律と、その打鍵 [(小節, 位置, 音高)]。"""
    ph = melody([t for b in bars[k:k + n] for t in [3] + [u for q, ns in b for u in [POS0 + q] + ns]])
    return ph, [(j, q, (t - NOTE0) // 2) for j, b in enumerate(split(ph)) for q, ns in b for t in ns]


def lines(bars):
    """小節ごとの旋律の打鍵。"""
    ph = melody([t for b in bars for t in [3] + [u for q, ns in b for u in [POS0 + q] + ns]])
    return [[(q, (t - NOTE0) // 2) for q, ns in b for t in ns] for b in split(ph)]


def shape(line, k, n, a, z):
    """k小節目から: 最初の小節は位置a以降、最後の小節は位置zより前の打鍵を、最初の音からの差で。"""
    r = [(j, q, p) for j in range(n) if k + j < len(line) for q, p in line[k + j] if (j > 0 or q >= a) and (j < n - 1 or q < z)]
    return tuple((j, q, p - r[0][2]) for j, q, p in r) if r else ()


def returns(line, x, count):
    """主題xが戻ってくる小節。移調していても、7割の打鍵が同じ位置と音程なら戻ったとみなす。"""
    P = [dict(b) for b in line]; out = []
    for k in range(count):
        c = {}
        for j, q, p in x:
            u = P[k + j].get(q) if k + j < len(P) else None
            if u is not None: c[u - p] = c.get(u - p, 0) + 1
        if c and max(c.values()) >= .7 * len(x): out.append(k)
    return out


def pick(bars, line, rng):
    """フレーズを選び、(フレーズの列, 鳴り始める小節の集合) を返す。"""
    B = len(bars)
    for _ in range(6):
        n = int(rng.integers(1, 9)); a, z = 0, 999
        if B <= n + 1: continue
        if rng.random() < .35: a = 12 * int(rng.integers(1, 4))          # 弱起や、途中で終わるフレーズ
        if rng.random() < .35: z = 12 * int(rng.integers(1, 4))
        s = [shape(line, k, n, a, z) for k in range(B - n + 1)]
        c = {}
        for x in s: c[x] = c.get(x, 0) + 1
        w = np.array([(c[x] if 4 <= len(x) <= 60 else 0) for x in s], float)
        if not w.any(): continue
        if rng.random() < .8: w = w ** 2                                 # 何度も戻ってくるものを主題として選びやすく
        else: w = (w > 0).astype(float)
        k = int(rng.choice(len(s), p=w / w.sum())); x = s[k]; at = returns(line, x, len(s)); k = at[0] if s[at[0]] == x else k
        ph = []
        for j, b in enumerate(split(tune(bars, k, n)[0])):
            ph.append(3)
            for q, ns in b:
                if (j == 0 and q < a) or (j == n - 1 and q > z): continue
                if q == z and ns: ns = []
                ph += [POS0 + q] + ns
        return ph, set(at)
    return None, set()


def join(parts, marks, base=0):
    return [t for j, p in enumerate(parts) for t in (([THEME] if base + j in marks else []) + p)]


def sample(ids, tags, room, rng, task=None):
    """1曲(長ければ一部分)から課題を1つ作る。返り値は (列, 当てさせる所)。"""
    bars = split(ids); B = len(bars)
    if B < 4: return None
    full = np.split(ids, np.nonzero(ids == 3)[0])[1:]; full[-1] = full[-1][full[-1] != 2]
    sk, md = thin(bars); task = task or ("A" if rng.random() < .5 else "B"); ph, marks = None, set()
    if rng.random() < .55: ph, marks = pick(bars, lines(bars), rng)
    t = np.where(rng.random(FIELDS) < .2, np.arange(FIELDS), tags)
    if rng.random() < .1: t = np.arange(FIELDS)
    head = [TAG0 + int(k) for k in t] + ([PHRASE] + ph + [SEP] if ph else [])
    x, y = (sk, md) if task == "A" else (md, [f.tolist() for f in full])
    cost = np.cumsum([0] + [len(a) + len(b) + 2 for a, b in zip(x, y)]); left = room - len(head) - 6
    if left < 200: return None
    a, z = 0, B
    if cost[-1] > left:                                                  # 入りきらない曲は、続いた小節の一部分
        if room < LEN: return None
        a = 0 if rng.random() < .4 else int(rng.integers(0, B)); z = int(np.searchsorted(cost, cost[a] + left, "right")) - 1
        if z - a < 4: return None
        if z == B: a = int(np.searchsorted(cost, cost[-1] - left))
    if ph and not any(a <= k < z for k in marks): ph, marks, head = None, set(), head[:FIELDS]     # 切り出した範囲に主題がない
    s, e = ([1] if a == 0 else []), ([2] if z == B else [])
    one = [SKEL if task == "A" else MIDL] + s + join(x[a:z], marks, a) + e
    two = [MIDL if task == "A" else FULL] + join(y[a:z], marks, a) + [END]
    v = np.array(head + one + two, np.int64); g = np.ones(len(v), bool); g[:len(head) + 1 if task == "A" else len(head) + len(one) + 1] = False
    return v, g


class Songs:
    def __init__(self):
        z = np.load(ROOT + "/data/pdmx/all.npz"); self.ids, self.size, self.bach = z["ids"], z["size"], z["bach"]; self.off = np.r_[0, np.cumsum(self.size)]
        i = np.arange(len(self.size)); self.train, self.val = i[~z["val"]], i[z["val"]]; self.key = z["key"]
        known = TAGS >= FIELDS; star = np.array([NAMES[k] == "星:4以上" for k in TAGS[:, 5]])
        w = np.where(known[:, 0], 3., 1.) * np.where(known[:, 2], 2., 1.) * np.where(star, 3., 1.) * np.clip(np.ceil(self.size / 2500), 1, 4)
        self.w = np.minimum(w, 24)

    def song(self, i): return self.ids[self.off[i]:self.off[i + 1]].astype(np.int64)


class Rows(torch.utils.data.IterableDataset):
    def __init__(self, d): self.d, self.cdf = d, np.cumsum(d.w[d.train]) / d.w[d.train].sum()

    def __iter__(self):
        i = torch.utils.data.get_worker_info(); rng = np.random.default_rng(500 + (i.id if i else 0)); torch.set_num_threads(1); hold = None
        while True:
            X, Y, room, miss = [], [], LEN + 1, 0
            while room >= 350 and miss < 6:
                k = int(self.d.train[min(np.searchsorted(self.cdf, rng.random()), len(self.cdf) - 1)])
                if hold is not None and not X: k, hold = hold, None
                if X and self.d.size[k] * 1.4 > room: miss += 1; hold = k; continue      # 入らない曲は次の行の先頭に回す
                c = sample(self.d.song(k), TAGS[k], room, rng)
                if c is None: miss += 1; continue
                x, y = c; m = (x >= NOTE0) & (x < VOCAB); s = int(rng.integers(-5, 7))
                if m.any() and x[m].min() + 2 * s >= NOTE0 and x[m].max() + 2 * s < VOCAB: x = np.where(m, x + 2 * s, x)
                X.append(x); Y.append(y); room -= len(x)
            yield np.concatenate(X + [np.zeros(room, np.int64)]), np.concatenate(Y + [np.zeros(room, bool)])


def loss_of(m, x, y, red="mean"):
    with torch.autocast(DEV, dtype=torch.bfloat16): lg = m(x[:, :-1])
    return F.cross_entropy(lg.float().flatten(0, 1), torch.where(y[:, 1:], x[:, 1:], 0).flatten(), ignore_index=0, reduction=red)


def held(d):
    """検証: 骨格+中間 (タグあり/なし)、細部。"""
    out = {}
    for name in ("骨格 タグあり", "骨格 タグなし", "細部"):
        R = []
        for i in d.val[:240]:
            rng = np.random.default_rng(int(i)); t = TAGS[i] if "なし" not in name else np.arange(FIELDS)
            c = sample(d.song(i)[:6000], t, LEN + 1, rng, "B" if name == "細部" else "A")
            if c: R.append(c)
        X = np.zeros((len(R) // 8 * 8, LEN + 1), np.int64); Y = np.zeros_like(X, bool)
        for j in range(len(X)): X[j, :len(R[j][0])] = R[j][0]; Y[j, :len(R[j][0])] = R[j][1]
        out[name] = torch.from_numpy(X), torch.from_numpy(Y)
    return out


@torch.no_grad()
def evaluate(m, val):
    m.eval(); r = {k: sum(loss_of(m, X[i:i + 8].to(DEV), Y[i:i + 8].to(DEV), "sum").item() for i in range(0, len(X), 8)) / Y.sum().item() for k, (X, Y) in val.items()}
    m.train(); return r


if __name__ == "__main__":
    d = Songs()
    if sys.argv[1] == "show":
        rng = np.random.default_rng(0); t = time.time(); L = {"A": [], "B": []}; bad = n = th = 0; mk = []; S = []; why = []
        for i in rng.choice(d.train, 400):
            for k in "AB":
                c = sample(d.song(i), TAGS[i], LEN + 1, rng, k)
                if c is None: continue
                x, y = c; L[k].append(len(x)); x = x.tolist(); n += 1
                if PHRASE in x: th += 1; mk.append(x[x.index(SEP):].count(THEME) / 2); bad += THEME not in x
                if k == "B" and 1 in x and 2 in x:                     # 細部を取り出すと元の曲に戻るか
                    o = 0; f = [u for u in x[x.index(FULL) + 1:-1] if u != THEME]; o = d.song(i).tolist(); w = [1] + f + [2] != o; bad += w; w and len(why) < 5 and why.append((int(i), len(f), len(o), o[:6]))
                if k == "A":
                    a = x[x.index(SKEL):x.index(MIDL)]; b = x[x.index(MIDL):]; bad += a.count(3) != b.count(3) or a.count(THEME) != b.count(THEME); S.append((len(a) / a.count(3), len(b) / b.count(3)))
        print(why); print("課題", n, "壊れ", bad, "フレーズ付き", th, "主題が鳴る回数 中央", np.median(mk), "平均 %.1f" % np.mean(mk), f"{(time.time() - t) / n * 1e3:.1f}ms/課題")
        print("長さ中央", {k: int(np.median(v)) for k, v in L.items()}, "1小節あたり 骨格 %.1f 中間 %.1f" % tuple(np.mean(S, 0)), "語彙", SIZE)
        it = iter(Rows(d)); t = time.time(); f = [(next(it)[0] != 0).mean() for _ in range(60)]; print("1行 %.0fms 埋まり %.2f" % ((time.time() - t) / 60 * 1e3, np.mean(f)))
    else:
        torch.manual_seed(0); torch.set_float32_matmul_precision("high"); steps, name, lr, bs = int(sys.argv[2]), sys.argv[3], 5e-4, 8
        dl = iter(torch.utils.data.DataLoader(Rows(d), batch_size=bs, num_workers=12, prefetch_factor=4, pin_memory=True))
        ck = torch.load(ROOT + "/gpt_pretrain.pt", weights_only=True); m = GPT(**{**ck["cfg"], "vocab": SIZE}); st = m.state_dict()
        for k, v in ck["state"].items():
            if k == "tok.weight": st[k][:len(v)] = v
            else: st[k] = v
        m.load_state_dict(st); m.to(DEV); f = torch.compile(m); opt = groups(m, lr); val = held(d); t0 = time.time(); print("検証", {k: len(v[0]) for k, v in val.items()}, flush=True)
        for i in range(1, steps + 1):
            x, y = (z.to(DEV, non_blocking=True) for z in next(dl))
            for g in opt.param_groups: g["lr"] = lr * min(i / 300, 0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * i / steps)))
            l = loss_of(f, x, y); opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            if i % 1000 == 0 or i == steps or i == 100:
                r = evaluate(f, val); print(f"{i}/{steps} 学習{l.item():.3f} 検証 " + " ".join(f"{k}{v:.3f}" for k, v in r.items()) + f" {(time.time() - t0) / 60:.1f}分", flush=True)
                torch.save(dict(state=m.state_dict(), cfg=m.cfg, step=i, val=r), f"{ROOT}/{name}.pt")
        import os; sys.stdout.flush(); os._exit(0)
