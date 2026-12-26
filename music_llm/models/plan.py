"""筋書き(小節ごとの調・和音・密度・主題の場所)を曲の最後まで書いてから、音を書くモデル。

  タグ [フレーズ] PLAN 主調 {[THEME] BAR 密度 調(主調から) 和音...}... END_PLAN FULL {[THEME] BAR 調(実際の高さ) 和音... 音...}... END
筋書きは学習曲の楽譜から測った注釈で、音楽の規則ではない。タグは先頭だけでなく、全部の位置に足し込む。

使い方: python -m music_llm.models.plan show | python -m music_llm.models.plan train ステップ数 出力名
"""
import math, os, pickle, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from music_llm.data.corpus import ROOT, NOTE0, POS0, VOCAB, G, bar_length
from music_llm.models.gpt import GPT, DEV, groups
from music_llm.models import form
from music_llm.models.form import PHRASE, SEP, THEME, END, LEN, NAMES, TAGS, FIELDS, split, lines, pick

if os.path.exists(ROOT + "/data/pdmx/harmony.npz"): _h = np.load(ROOT + "/data/pdmx/harmony.npz"); HV = [v.split("\t") for v in _h["V"]]; HR, HO = _h["rows"], np.r_[0, np.cumsum(_h["size"])]
else: HV, HR, HO = form.WORDS["harmony"], None, None
METERS = ["拍子:?"] + [f"拍子:{k}" for k in (2, 3, 4, 6)] + ["拍子:他"]; LV = 6
PLAN, FULL = form.SKEL, form.FULL
METER0 = form.TAG0 + len(NAMES); HOME0 = METER0 + len(METERS); REL0 = HOME0 + 12; ABS0 = REL0 + 24; LEV0 = ABS0 + 24; BEAT0 = LEV0 + LV
DEG0 = BEAT0 + 16; FIG0 = DEG0 + len(HV[0]); APP0 = FIG0 + len(HV[1]); SIZE = APP0 + len(HV[2]); NF = FIELDS + 1
NOFIG, NOAPP = HV[1].index("-"), HV[2].index("-")


def meter(beats): return METER0 + (beats - 1 if beats in (2, 3, 4) else 4 if beats == 6 else 5)


def level(n, beats):
    """1拍あたりの打鍵数を6段階に。"""
    return int(np.searchsorted([.5, 1.5, 2.5, 4, 6.5], n / max(beats, 1)))


def chords(rows, B):
    """小節ごとの [(拍, 調, 和音のID...)]。小節の頭は必ず書き、あとは変わった所だけ。"""
    out, last = [[] for _ in range(B)], None
    for b, q, k, d, f, a in rows.tolist():
        if b >= B or q > 15: continue
        if q == 0 or (k, d, f, a) != last: out[b].append((q, k, [DEG0 + d] + ([FIG0 + f] if f != NOFIG else []) + ([APP0 + a] if a != NOAPP else [])))
        last = (k, d, f, a)
    return out


def written(ch, home=None):
    """1小節の和声。home を渡すと調を主調からの距離で、渡さなければ実際の高さで書く。"""
    out, key = [], None
    for q, k, c in ch:
        if q: out.append(BEAT0 + q)
        if k != key: out.append((REL0 + (k % 12 - home) % 12 if home is not None else ABS0 + k % 12) + 12 * (k // 12)); key = k
        out += c
    return out


def home_of(rows):
    return int(np.bincount(rows[:, 2] % 12, minlength=12).argmax())


def plan_of(ch, lev, home, marks):
    return [PLAN, HOME0 + home] + [t for b, c in enumerate(ch) for t in ([THEME] if b in marks else []) + [3, LEV0 + lev[b]] + written(c, home)] + [2]


def sample(i, d, room, rng, whole=False):
    ids = d.song(i); bars = split(ids); B = len(bars)
    if B < 4: return None
    rows = HR[HO[i]:HO[i + 1]]; ch = chords(rows, B); q = np.bincount(rows[:, 0], minlength=B)[:B]; bt = bar_length((np.maximum(q, 1) * G).tolist()) // G
    lev = [level(sum((t - NOTE0) % 2 for _, ns in b for t in ns), q[j]) for j, b in enumerate(bars)]; home = home_of(rows)
    t = np.where(rng.random(FIELDS) < .15, np.arange(FIELDS), TAGS[i]); mt = METER0 if rng.random() < .15 else meter(bt)
    if whole: t, mt = TAGS[i], meter(bt)
    elif rng.random() < .1: t, mt = np.arange(FIELDS), METER0
    ph, marks = pick(bars, lines(bars), rng) if rng.random() < .55 else (None, set())
    tags = [form.TAG0 + int(k) for k in t] + [mt]; head = tags + ([PHRASE] + ph + [SEP] if ph else []); pl = plan_of(ch, lev, home, marks)
    full = np.split(ids, np.nonzero(ids == 3)[0])[1:]; full[-1] = full[-1][full[-1] != 2]
    body = [([THEME] if b in marks else []) + [3] + written(ch[b]) + full[b][1:].tolist() for b in range(B)]
    cost = np.r_[0, np.cumsum([len(x) for x in body])]; left = room - len(head) - len(pl) - 4
    if left < 200: return None
    a, z = 0, B
    if cost[-1] > left:                                                  # 筋書きは全部見せ、音は続いた一部分
        if room < LEN: return None
        a = 0 if rng.random() < .4 else int(rng.integers(0, B)); z = int(np.searchsorted(cost, cost[a] + left, "right")) - 1
        if z - a < 2: return None
        if z == B: a = int(np.searchsorted(cost, cost[-1] - left))
    v = np.array(head + pl + [FULL] + [x for y in body[a:z] for x in y] + ([END] if z == B else []), np.int64)
    g = np.ones(len(v), bool); g[:len(head) + 1] = False; g[len(head) + len(pl)] = a == 0
    if a: g[len(head) + len(pl) + 1:len(head) + len(pl) + 1 + len(body[a])] = False      # 途中から始まるときの最初の小節は見せるだけ
    return v, g, np.array(tags)


def move(x, s):
    """s半音の移調。"""
    m = (x >= NOTE0) & (x < VOCAB)
    if m.any() and (x[m].min() + 2 * s < NOTE0 or x[m].max() + 2 * s >= VOCAB): return x
    x = np.where(m, x + 2 * s, x); h = (x >= HOME0) & (x < REL0); x = np.where(h, HOME0 + (x - HOME0 + s) % 12, x)
    k = (x >= ABS0) & (x < LEV0); r = x - ABS0; return np.where(k, ABS0 + (r % 12 + s) % 12 + 12 * (r // 12), x)


def human():
    """人が付けた分析から、筋書きだけの手本を作る。"""
    from music_llm.models.analyse import dataset, STEP
    D, V = dataset(); assert V == HV; R = pickle.load(open(ROOT + "/data/harmony/pairs.pkl", "rb")); out = []
    for f in sorted(D):
        Y, bars = D[f][1], R[f][1]; rows, lev, o = [], [], 0; L = []
        for b, (l, ns, _) in enumerate(bars):
            T = max(1, round(l / STEP)); lev.append(level(len(ns), l)); L.append(max(1, math.ceil(l)))
            for q in range(L[-1]):
                y = Y[min(o + 2 * q, o + T - 1)]
                if y[0] >= 0: rows.append((b, q, *y))
            o += T
        rows = np.array(rows); ch = chords(rows, len(bars))
        if len(bars) < 8 or len(bars) > 300 or not all(ch[1:]): continue
        h = home_of(rows); tags = np.array([form.TAG0 + k for k in range(FIELDS)] + [meter(bar_length([x * G for x in L]) // G)])
        v = np.concatenate([tags, plan_of(ch, lev, h, set())]).astype(np.int64); g = np.ones(len(v), bool); g[:NF + 1] = False; out.append((v, g, tags))
    return out


class Rows(torch.utils.data.IterableDataset):
    def __init__(self, d, H): self.d, self.H, self.cdf = d, H, np.cumsum(d.w[d.train]) / d.w[d.train].sum()

    def __iter__(self):
        i = torch.utils.data.get_worker_info(); rng = np.random.default_rng(900 + (i.id if i else 0)); torch.set_num_threads(1); hold = None
        while True:
            X, Y, C, I, room, miss = [], [], [], [], LEN + 1, 0
            while room >= 350 and miss < 6:
                if X and rng.random() < .15: c = self.H[int(rng.integers(len(self.H)))]; c = c if len(c[0]) <= room else None
                else:
                    k = int(self.d.train[min(np.searchsorted(self.cdf, rng.random()), len(self.cdf) - 1)])
                    if hold is not None and not X: k, hold = hold, None
                    if X and self.d.size[k] * 1.5 > room: miss += 1; hold = k; continue
                    c = sample(k, self.d, room, rng)
                if c is None: miss += 1; continue
                x, y, t = c; I.append(np.full(len(x), len(C))); C.append(t); X.append(move(x, int(rng.integers(-5, 7)))); Y.append(y); room -= len(x)
            C = np.array((C + [np.zeros(NF, np.int64)] * 32)[:32]); I = np.minimum(np.concatenate(I + [np.full(room, 31)]), 31)
            yield np.concatenate(X + [np.zeros(room, np.int64)]), np.concatenate(Y + [np.zeros(room, bool)]), C, I


class Net(GPT):
    """タグの和を、すべての位置の入力に足す。"""
    def __init__(self, **k): super().__init__(**k); self.cond = nn.Linear(k["d"], k["d"], bias=False); nn.init.eye_(self.cond.weight); self.tags = None

    def forward(self, x, caches=None, start=0, C=None, I=None):
        h = self.tok(x); C = self.tags if C is None else C; e = self.cond(self.tok(C).sum(-2))
        h = h + (e.gather(1, I[:, :x.shape[1], None].expand(-1, -1, h.shape[-1])) if I is not None else e[:, None])
        rot = self.cos[start:start + x.shape[1]], self.sin[start:start + x.shape[1]]
        for i, b in enumerate(self.blocks): h = b(h, rot, None if caches is None else (*caches[i], start))
        return self.norm(h) @ self.tok.weight.T


def loss_of(m, x, y, C, I, red="mean"):
    with torch.autocast(DEV, dtype=torch.bfloat16): lg = m(x[:, :-1], C=C, I=I)
    return F.cross_entropy(lg.float().flatten(0, 1), torch.where(y[:, 1:], x[:, 1:], 0).flatten(), ignore_index=0, reduction=red)


def held(d):
    R = []
    for i in d.val[:300]:
        c = sample(int(i), d, LEN + 1, np.random.default_rng(int(i)), True)
        if c: R.append(c)
    R = R[:len(R) // 8 * 8]; X = np.zeros((len(R), LEN + 1), np.int64); P, N = np.zeros_like(X, bool), np.zeros_like(X, bool); C = np.zeros((len(R), 32, NF), np.int64)
    for j, (x, g, t) in enumerate(R): X[j, :len(x)] = x; f = int(np.nonzero(x == FULL)[0][0]); P[j, :f] = g[:f]; N[j, f:len(x)] = g[f:]; C[j, 0] = t
    C0 = C.copy(); C0[:, 0] = np.r_[form.TAG0 + np.arange(FIELDS), METER0]; X0 = X.copy(); X0[:, :NF] = C0[:, 0]
    return {k: [torch.from_numpy(z) for z in v] for k, v in {"筋書き タグあり": (X, P, C), "筋書き タグなし": (X0, P, C0), "音": (X, N, C)}.items()}


@torch.no_grad()
def evaluate(m, val):
    m.eval(); r = {}
    for k, (X, Y, C) in val.items():
        I = torch.zeros(8, LEN + 1, dtype=torch.long, device=DEV); r[k] = sum(loss_of(m, X[i:i + 8].to(DEV), Y[i:i + 8].to(DEV), C[i:i + 8].to(DEV), I, "sum").item() for i in range(0, len(X), 8)) / Y.sum().item()
    m.train(); return r


if __name__ == "__main__":
    d = form.Songs()
    if sys.argv[1] == "show":
        rng = np.random.default_rng(0); n = bad = 0; L, P, K = [], [], []; t = time.time()
        for i in rng.choice(d.train, 500):
            c = sample(int(i), d, LEN + 1, rng, True)
            if c is None: continue
            x, g, tg = c; n += 1; x = x.tolist(); f = x.index(FULL); L.append(len(x)); b = x[:f].count(3) - (x[:x.index(SEP)].count(3) if SEP in x else 0); P.append((f - (x.index(PLAN))) / b)
            r = HR[HO[i]:HO[i + 1]]; K.append((np.diff(r[:, 2]) != 0).sum() / b * 16)
            if x[-1] == END and x[f + 1:].count(3) == b: bad += [1] + [u for u in x[f + 1:] if u < VOCAB] + [2] != d.song(i).tolist()
        print("課題", n, "元の曲に戻らない", bad, "長さ中央", int(np.median(L)), "筋書き/小節 %.1f" % np.mean(P), "転調/16小節 中央%.1f 平均%.1f" % (np.median(K), np.mean(K)), "語彙", SIZE, f"{(time.time() - t) / n * 1e3:.0f}ms/課題")
        H = human(); print("人の筋書き", len(H), "長さ中央", int(np.median([len(h[0]) for h in H])))
        a = sample(int(d.val[3]), d, LEN + 1, rng, True)[0]; s = move(a, 3); print("移調で変わる数", (a != s).sum(), "語彙内", s.max() < SIZE); print(a[a >= VOCAB][:60])
        it = iter(Rows(d, H)); t = time.time(); f = [(next(it)[0] != 0).mean() for _ in range(40)]; print("1行 %.0fms 埋まり %.2f" % ((time.time() - t) / 40 * 1e3, np.mean(f)))
    else:
        torch.manual_seed(0); torch.set_float32_matmul_precision("high"); steps, name, lr, bs = int(sys.argv[2]), sys.argv[3], 5e-4, 8
        dl = iter(torch.utils.data.DataLoader(Rows(d, human()), batch_size=bs, num_workers=12, prefetch_factor=4, pin_memory=True))
        ck = torch.load(ROOT + "/gpt_form.pt", weights_only=True); m = Net(**{**ck["cfg"], "vocab": SIZE}); st = m.state_dict()
        for k, v in ck["state"].items():
            if k == "tok.weight": st[k][:len(v)] = v
            else: st[k] = v
        st["cond.weight"] *= .3; m.load_state_dict(st); m.to(DEV); f = torch.compile(m); opt = groups(m, lr); val = held(d); t0 = time.time()
        for i in range(1, steps + 1):
            x, y, C, I = (z.to(DEV, non_blocking=True) for z in next(dl))
            for g in opt.param_groups: g["lr"] = lr * min(i / 300, 0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * i / steps)))
            l = loss_of(f, x, y, C, I); opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            if i % 1000 == 0 or i == steps or i == 100:
                r = evaluate(f, val); print(f"{i}/{steps} 学習{l.item():.3f} 検証 " + " ".join(f"{k}{v:.3f}" for k, v in r.items()) + f" {(time.time() - t0) / 60:.1f}分", flush=True)
                torch.save(dict(state=m.state_dict(), cfg=m.cfg, step=i, val=r), f"{ROOT}/{name}.pt")
        sys.stdout.flush(); os._exit(0)
