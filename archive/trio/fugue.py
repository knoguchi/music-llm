"""主題の入り(どの声部に、いつ、どの調で)を固定し、間をモデルに書かせる。

使い方: python -m archive.trio.fugue 乱数 major|minor [並行して書く本数]
和音の進行は、コラールから学んだ進み方(archive.trio.harmony)で、主題の入りと区間ごとの調に合わせて先に計画する。
主題はモデルが第2Vn独りで書いた2小節から選ぶ。固定するのは主題の入りと、最後のV→iの低音と終止和音だけ。
間は N 本を並行して書き、小節ごとに「決められた音へどれだけ自然につながるか」の確率で選び直す(粒子フィルタ)。
"""
import copy, json, math, os, subprocess, sys, time
import numpy as np
import torch
from archive.trio import harmony
torch.set_num_threads(1)          # 同時に何本も走らせてもCPUを取り合わない
from archive.trio.trio import DEV, LO, P, ROOT, split
from archive.trio.trio_gen import decode, load, midi, motifs

RANGE = [(36, 62), (55, 84), (57, 88)]          # 低音、第2Vn、第1Vn
MINOR, MAJOR = [0, 2, 3, 5, 7, 8, 10], [0, 2, 4, 5, 7, 9, 11]
NAMES = ["低音", "第2Vn", "第1Vn"]
INF = 10**9


class Plan:
    def __init__(self, L, bars):
        self.L, self.bars = L, bars
        self.fixed = [{}, {}, {}]               # 声部 → {時刻: (長さ, 音高の候補)}
        self.win = [[], [], []]                 # 主題が占める区間
        self.entries, self.first = [], [INF] * 3
        self.motor = 0                          # 0でなければ、この間隔ごとにどこかの声部が必ず音を打つ
        self.lead = None                        # (時刻) → 1/16で走る役のVn
        self.lean = [{}, {}, {}]                # 声部 → 長さの好み {長さ: 加点}
        self.bias = None                        # (拍, 声部, 拍頭か) → 各音高への加点

    def add(self, v, t, notes, label):
        for a, d, p in notes:
            self.fixed[v][t + a] = (d, (p,))
        self.win[v].append((t, t + notes[-1][0] + notes[-1][1]))
        self.first[v] = min(self.first[v], t)
        self.entries.append(dict(bar=t // self.L + 1, voice=NAMES[v], v=v, t=t, notes=notes, label=label))

    def seal(self):
        self.times = sorted({t for f in self.fixed for t in f})
        for w in self.win:
            w.sort()

    def harmonize(self, keys, chords, fixed, rng):
        """区間の調 keys と、決まっている音・終止 fixed に合う和音を計画し、音への加点に直す。"""
        end = self.bars * self.L
        voices = [[[t, d, ps[0]] for t, (d, ps) in f.items() if len(ps) == 1] for f in self.fixed]
        self.keys = keys
        self.chords, _ = harmony.plan(harmony.beats_of(voices, end), keys, {**chords, **fixed}, rng=rng)
        b = np.zeros((end // 24, 3, 2, P))
        pc = np.arange(LO, LO + P) % 12
        for t, c in enumerate(self.chords):
            root, kind = harmony.CH[c]
            inn = harmony.TONES[c][pc] > 0
            k, m = keys[t]
            scale = np.isin((pc - k) % 12, MAJOR if m else MINOR + [11])
            for on in (0, 1):
                x = np.where(inn, 0.0, -1.8 if on else -0.4) + np.where(inn | scale, 0.0, -1.5)
                b[t, :, on] = x
            # 低音は拍の頭で根音を踏む。和音が変わる拍ではとくに強く
            new = t == 0 or self.chords[t - 1] != c
            b[t, 0, 1] += (4.0 if new else 1.5) * ((pc - root) % 12 == 0) - 0.8 * ((pc - root) % 12 == 7) - 2.0 * ~inn
        self.bias = b

    def inside(self, v, t):
        return any(a <= t < b for a, b in self.win[v])

    def room(self, v, t):
        return min([a for a, _ in self.win[v] if a > t], default=INF) - t

    def next(self, t):
        return next((x for x in self.times if x > t), INF)


class Writer:
    def __init__(self, model, vocab):
        self.m, self.vocab = model, vocab
        self.kind = [t if isinstance(t, str) else t[0] for t in vocab.v]
        val = lambda k: np.array([t[1] if x == k else -1 for t, x in zip(vocab.v, self.kind)])
        self.pos, self.dur, self.n0 = val("POS"), val("DUR"), vocab.note0
        self.bar, self.eos = vocab.id["BAR"], vocab.id["EOS"]

    def allowed(self, s, plan):
        ok = np.zeros(len(self.vocab.v), bool)
        L, now, t0, prev = plan.L, s["now"], s["bar"] * plan.L, s["prev"]
        if prev == "HEAD":
            ok[self.bar] = True; return ok
        can = lambda v, t: (t >= plan.first[v] and s["busy"][v] <= t and not plan.inside(v, t) and plan.room(v, t) >= 6)
        if prev == "NOTE":
            v = s["v"]
            if now in plan.fixed[v]:
                ok[self.vocab.id[("DUR", plan.fixed[v][now][0])]] = True
            else:
                most = plan.room(v, now)
                if plan.motor:                  # 次の刻みで打てる声部がほかに無ければ、自分が打てる長さに抑える
                    t1 = (now // plan.motor + 1) * plan.motor
                    if not any(u != v and (t1 in plan.fixed[u] or can(u, t1)) for u in range(3)):
                        most = min(most, t1 - now)
                ok |= (self.dur > 0) & (self.dur <= most)
            return ok
        pend = [v for v in range(s["v"] + 1, 3) if now in plan.fixed[v]] if prev != "BAR" else []
        if prev in ("POS", "DUR"):
            fresh = dict(s["fresh"])
            for u in pend:
                if len(plan.fixed[u][now][1]) == 1:
                    fresh[u] = (s["last"][u], plan.fixed[u][now][1][0])
            for v in range(s["v"] + 1, 3):
                base = self.n0 + v * P - LO
                if pend and v == pend[0]:
                    for p in plan.fixed[v][now][1]:
                        ok[base + p] = True
                    break
                if not can(v, now):
                    continue
                for p in range(RANGE[v][0], RANGE[v][1] + 1):
                    ok[base + p] = True
                a = s["last"][v]
                for u, (o, q) in fresh.items():
                    if u == v or a is None or o is None or o == q or abs(a - o) % 12 not in (0, 7):
                        continue
                    for p in range(RANGE[v][0], RANGE[v][1] + 1):
                        if p != a and abs(p - q) % 12 == abs(a - o) % 12:
                            ok[base + p] = False
        if prev in ("POS", "DUR") and plan.motor and now % 12 and not pend:
            q = ok.copy(); q[self.n0:self.n0 + P] = False
            if prev == "DUR" or q.any():
                ok = q
            # 第1Vnが走る小節では、1/16の裏は第1Vnに譲る
            if plan.lead and plan.lead(now) == 2 and ok[self.n0 + 2 * P:].any():
                ok[self.n0 + P:self.n0 + 2 * P] = False
        if prev in ("BAR", "DUR") and not pend:
            cur = -1 if prev == "BAR" else now
            F = plan.next(max(cur, t0 - 1))
            for i in np.nonzero((self.pos >= 0) & (self.pos < L))[0]:
                t = t0 + self.pos[i]
                if cur < t <= F and (t == F or any(can(v, t) for v in range(3))):
                    ok[i] = True
            if s["bar"] + 1 < plan.bars:
                ok[self.bar] = F >= t0 + L
                if plan.motor:                  # 次の刻みまでに打てる音があるなら、飛ばして先へ進めない
                    lim = t0 if cur < 0 else ((now // plan.motor + 1) * plan.motor)
                    soon = ok & (self.pos >= 0) & (self.pos + t0 <= lim)
                    if lim < t0 + L and soon.any():
                        ok = soon
            else:
                ok[self.eos] = F == INF and prev == "DUR"
        return ok

    @torch.no_grad()
    def write(self, head, plan, N, temp=0.9, top_p=0.95, power=1.0, every=False):
        kids = [dict(ids=[self.vocab.id[h] for h in head], bar=-1, now=0, prev="HEAD", v=-1, last=[None] * 3,
                     busy=[0] * 3, fresh={}, w=0.0, done=False) for _ in range(N)]
        for target in range(plan.bars + 1):                 # 全員が target 小節目の頭(または終わり)に着くまで進める
            while True:
                act = [s for s in kids if not s["done"] and s["bar"] < target]
                if not act:
                    break
                n = max(len(s["ids"]) for s in act)
                x = torch.tensor([s["ids"] + [0] * (n - len(s["ids"])) for s in act], device=DEV)
                with torch.autocast(DEV, dtype=torch.bfloat16):
                    h = self.m(x)
                end = torch.tensor([len(s["ids"]) - 1 for s in act], device=DEV)
                lg = h[torch.arange(len(act), device=DEV), end].float().cpu()
                add = torch.zeros_like(lg)
                for i, s in enumerate(act):
                    if s["prev"] == "NOTE":
                        lean = dict(plan.lean[s["v"]])
                        if plan.lead and s["v"] > 0:
                            lean.update({6: 1.0, 24: -1, 36: -2, 48: -2, 72: -4, 96: -4} if plan.lead(s["now"]) == s["v"] else {6: -1.5, 12: 0.5})
                        for d, x in lean.items():
                            add[i, self.vocab.id[("DUR", d)]] = x
                if plan.bias is not None:
                    for i, s in enumerate(act):
                        if s["prev"] in ("POS", "DUR"):
                            t = s["now"]
                            add[i, self.n0:] = torch.from_numpy(plan.bias[t // 24, :, int(t % 24 == 0)].ravel())
                ok = torch.from_numpy(np.stack([self.allowed(s, plan) for s in act]))
                if not ok.any(1).all():
                    raise RuntimeError("置ける音がない")
                logp = lg.log_softmax(-1).masked_fill(~ok, -1e9)
                gain = logp.logsumexp(-1).tolist()
                p, o = ((logp + add) / temp).softmax(-1).sort(-1, descending=True)
                p[p.cumsum(-1) - p > top_p] = 0
                pick = o.gather(1, torch.multinomial(p, 1))[:, 0].tolist()
                for s, g, k in zip(act, gain, pick):
                    s["w"] += g; s["ids"].append(k)
                    t, kind = self.vocab.v[k], self.kind[k]
                    if kind == "EOS":
                        s["done"] = True
                    elif kind == "BAR":
                        s["bar"] += 1
                    elif kind == "POS":
                        s["now"], s["v"], s["fresh"] = s["bar"] * plan.L + t[1], -1, {}
                    elif kind == "NOTE":
                        s["v"] = t[1]; s["fresh"][t[1]] = (s["last"][t[1]], t[2]); s["last"][t[1]] = t[2]
                    elif kind == "DUR":
                        s["busy"][s["v"]] = s["now"] + t[1]
                    s["prev"] = kind
            if N > 1 and not every and target < plan.bars:
                w = np.array([s["w"] for s in kids]) * power
                w = np.exp(w - w.max()); w /= w.sum()
                if 1 / (w ** 2).sum() < N / 2:
                    u = (np.arange(N) + torch.rand(1).item()) / N
                    j = np.minimum(np.searchsorted(np.cumsum(w), u), N - 1)
                    kids = [copy.deepcopy(kids[i]) for i in j]
                    for s in kids:
                        s["w"] = 0.0
        if every:
            return [s["ids"] for s in kids]
        return max(kids, key=lambda s: s["w"])["ids"]


def move(notes, key, major, to_key, to_major, v, center):
    """主題を別の調へ。同じ旋法へはそのまま、違う旋法へは音階の段数を保って移し、声部の音域に入る高さを選ぶ。"""
    out = []
    for a, d, p in notes:
        r = p - key
        if to_major != major:
            src, dst = (MAJOR, MINOR) if major else (MINOR, MAJOR)
            o, c = divmod(r, 12)
            i = min(range(7), key=lambda j: (abs(src[j] - c), -j))
            r = 12 * o + dst[i]
            if c == 11: r = 12 * o + 11
        out.append([a, d, r + to_key])
    mid = sum(n[2] for n in out) / len(out)
    k = 12 * round((center - mid) / 12)
    while max(n[2] for n in out) + k > RANGE[v][1]: k -= 12
    while min(n[2] for n in out) + k < RANGE[v][0]: k += 12
    return [[a, d, p + k] for a, d, p in out]


def at(notes, t):
    return next((p for a, d, p in notes if a <= t < a + d), None)


def clash(x, y, off, end):
    """yをoffだけ遅らせて重ねたとき、拍の頭で不協和になる割合。"""
    bad = tot = 0
    for t in range(off, end, 24):
        p, q = at(x, t), at(y, t - off)
        if p is not None and q is not None:
            tot += 1; bad += abs(p - q) % 12 in (1, 2, 6, 10, 11)
    return bad / tot if tot else 1.0


def subject(wr, head, key, major, L, bank, tries=576):
    """モデルに第2Vn独りで2小節と次の頭まで書かせ、主題らしい条件を満たすものから選ぶ。"""
    plan = Plan(L, 3)
    plan.lean[1] = {6: 0.8, 24: -0.7, 36: -2.5, 48: -4, 72: -4, 96: -4, 8: -4, 4: -4, 3: -4}
    plan.first = [INF, 0, INF]
    plan.fixed[1][0] = (12, tuple(p for p in range(62, 80) if (p - key) % 12 in (0, 7)))
    good, why = [], {}
    tonic = harmony.CH.index((key, "長" if major else "短"))
    for trial in range(9):                                 # 出だしの長さ3通り × 和音の計画3通り
        d = (6, 12, 24)[trial % 3]
        plan.fixed[1] = {0: (d, plan.fixed[1][0][1])}
        plan.win[1] = [(0, d), (2 * L, 3 * L)]
        plan.fixed[1][2 * L] = (24, tuple(p for p in range(57, 84) if (p - key) % 12 in (0, 4 if major else 3, 7)))
        plan.fixed[1][2 * L + 24] = (72, tuple(range(57, 84)))
        plan.seal()
        plan.harmonize([(key, major)] * (3 * L // 24), {0: tonic, 2 * L // 24: tonic}, {}, np.random.default_rng(torch.randint(10**6, (1,)).item()))
        for ids in wr.write(head, plan, tries // 9, temp=1.0, every=True):
            s = decode(ids, wr.vocab)
            n = [x for x in s["voices"][1] if x[0] <= 2 * L]
            p = [x[2] for x in n]; steps = [b - a for a, b in zip(p, p[1:])]
            gaps = sum(b[0] - a[0] - a[1] for a, b in zip(n, n[1:]))
            rules = dict(拍に乗る=all(x[1] in (6, 12, 18, 24, 36, 48) and x[0] % 6 == 0 for x in n), 音数=14 <= len(n) <= 30, 十六分=sum(x[1] == 6 for x in n) >= 8, 頭=sum(x[0] < 48 for x in n) >= 4,
                         走る=len({x[0] // 12 for x in n}) >= 15, 音域=7 <= max(p) - min(p) <= 16, リズム=len({x[1] for x in n[:-1]}) >= 2, 休み=gaps <= 24,
                         跳躍幅=max(map(abs, steps), default=99) <= 12, 跳躍数=sum(abs(x) > 2 for x in steps) >= 2,
                         同音=steps.count(0) <= 4, 音の種類=len(set(p)) >= 5, 調=all((q - key) % 12 in (MAJOR + [6] if major else MINOR + [11, 9]) for q in p))
            for k, x in rules.items():
                why[k] = why.get(k, 0) + (not x)
            if not all(rules.values()):
                continue
            if any(m in bank for _, m in motifs(dict(s, key=key, major=major, voices=[[], n, []]), 1, 8)):
                continue
            # ストレッタが組めるもの(半小節か1小節遅れで重なるもの)を優先する
            best = min((clash(n, move(n, key, major, key + k, major, 2, 76), off, 2 * L), off, k) for off in (L // 2, L) for k in (0, 7))
            pc = harmony.beats_of([n], 2 * L + 24)
            ll = harmony.plan(pc, [(key, major)] * len(pc))[1] / len(pc)       # 安定した和音が付くほど大きい
            good.append((3 * best[0] - ll, len(good), n, best))
    if not good:
        raise RuntimeError(f"条件に合う主題がない {why}")
    print("主題の候補", len(good), "落ちた理由", why, flush=True)
    good.sort()
    return good[0][2], good[0][3], len(good)


def degree(p, key, major):
    """音高 → (音階の段数, 半音のずれ)"""
    sc = MAJOR if major else MINOR
    o, c = divmod(p - key, 12)
    i = max(j for j in range(7) if sc[j] <= c)
    return 7 * o + i, c - sc[i]


def slide(notes, key, major, n, v, center):
    """調の中でn段ずらす(ゼクエンツ)。"""
    sc, out = MAJOR if major else MINOR, []
    for a, d, p in notes:
        i, x = degree(p, key, major)
        o, i = divmod(i + n, 7)
        out.append([a, d, key + 12 * o + sc[i] + (x if n == 0 else 0)])
    return move(out, key, major, key, major, v, center)


def design(sub, st, key, major, L, rng):
    """入りの設計。2小節の主題を、提示→平行調→下属・属→ストレッタの順に置き、和音を計画する。"""
    C = [48, 67, 75]
    rel = [(8, 2, 9, False, "平行短調"), (10, 1, 4, False, "平行短調の属調")] if major else [(8, 2, 3, True, "平行長調"), (10, 1, 10, True, "平行長調の属調")]
    E = [(0, 1, 0, major, "主調"), (2, 2, 7, major, "属調"), (4, 0, 0, major, "主調")] + rel + [
         (14, 1, 5, major, "下属調"), (16, 0, 7, major, "属調")]
    plan, B = Plan(L, 29), L // 24
    for bar, v, k, m, name in E:
        plan.add(v, bar * L, move(sub, key, major, key + k, m, v, C[v]), name)
    plan.add(1, 21 * L, move(sub, key, major, key, major, 1, C[1]), "主調 ストレッタ")
    plan.add(2, 21 * L + st[1], move(sub, key, major, key + st[2], major, 2, C[2]), ("主調" if st[2] == 0 else "属調") + " ストレッタ")
    plan.add(0, 24 * L, move(sub, key, major, key, major, 0, C[0]), "主調")
    # 間奏: 主題の頭の半小節を、5度ずつ下がる和音の上で第1Vnと第2Vnが交互に受け渡す
    near = {8: ((key + rel[0][2]) % 12, rel[0][3]), 14: ((key + 5) % 12, major), 21: (key, major)}
    head, run, eps = [[a, min(d, L // 2 - a), p] for a, d, p in sub if a < L // 2], {}, {}
    for a, b, roots in ((6, 8, (2, 5, 1, 4)), (12, 14, (2, 5, 1, 4)), (18, 21, (3, 6, 2, 5, 1, 4))):
        k, m = near[b]
        sc = MAJOR if m else MINOR
        base = move(head, key, major, k, m, 2, 74)
        for i, d in enumerate(roots):
            t, v = a * L + i * L // 2, 2 - i % 2
            n = slide(base, k, m, d if d < 4 else d - 7, v, (0, 70, 75)[v])
            plan.add(v, t, n, "間奏")
            run[t] = n
            pcs = {(sc[(d + j) % 7] + (1 if not m and (d + j) % 7 == 6 and d == 4 else 0)) % 12 for j in (0, 2, 4)}
            c = next(i for i, (r0, ty) in enumerate(harmony.CH) if r0 == (k + sc[d]) % 12 and {(x + r0 - k) % 12 for x in harmony.TYPES[ty]} == pcs)
            eps[t // 24] = eps[t // 24 + 1] = c
    # 溜め: 主題が全員で戻る前の2小節、低音は属音を1/8で踏み続ける
    dom = [p for p in range(40, 58) if (p - key) % 12 == 7][0]
    for t in range(19 * L, 21 * L, 12):
        plan.fixed[0][t] = (12, (dom,))
    plan.win[0].append((19 * L, 21 * L))
    # 主題に戻る直前だけ減七を打つ
    eps[21 * B - 1] = harmony.CH.index(((key + 11) % 12, "減7"))
    # 区間ごとの調。間奏は前半が前の調、後半が次の調
    home, spans = (key, major), []
    for (bar, _, k, m, _), nxt in zip(E, [e[0] for e in E[1:]] + [21]):
        spans.append((bar, nxt, ((key + k) % 12, m)))
    keys = []
    for i, (a, b, k) in enumerate(spans):
        nk = spans[i + 1][2] if i + 1 < len(spans) else home
        keys += [k if t < a + 2 else nk for t in [a + q / B for q in range((b - a) * B)]]
    keys += [home] * (29 * B - len(keys))
    idx = lambda r, n: harmony.CH.index((r % 12, n))
    tri = lambda k: idx(k[0], "長" if k[1] else "短")
    stops = {}                                            # 区間の変わり目は V→I で着地する
    for a in (4, 8, 14, 21, 24):
        k = keys[a * B]
        first = {p % 12 for f in plan.fixed for t, (d, ps) in f.items() if t == a * L and len(ps) == 1 for p in ps}
        if first <= {p for p in range(12) if harmony.TONES[tri(k)][p]}:
            stops[a * B - 1], stops[a * B] = idx(k[0] + 7, "長"), tri(k)
    stops = {**eps, **stops, 21 * B - 1: eps[21 * B - 1]}
    # 終止: 低音がV→I、最後の小節は主和音
    t, third = 27 * L + L // 2, 4 if major else 3
    dom = [p for p in range(40, 58) if (p - key) % 12 == 7][0]
    plan.fixed[0][t] = (L // 2, (dom,)); plan.win[0].append((t, 28 * L))
    for v, pcs in ((0, (0,)), (1, (third, 7)), (2, (0,))):
        plan.fixed[v][28 * L] = (L, tuple(p for p in range(RANGE[v][0], RANGE[v][1] - 6) if (p - key) % 12 in pcs))
        plan.win[v].append((28 * L, 29 * L))
    end = {27 * B + 2: idx(key + 7, "長"), 27 * B + 3: idx(key + 7, "属7"), **{28 * B + q: tri(home) for q in range(B)}}
    plan.motor = 6
    plan.lean[0] = {6: -5, 18: -3, 12: 1.0, 24: -1.5, 36: -4, 48: -4.5, 72: -6, 96: -6}         # 低音は1/8で刻む
    plan.lead = lambda t: 2 - (t // L) % 2
    plan.first[0] = 0                                     # 協奏曲らしく、低音は最初から刻む
    plan.seal()
    plan.harmonize(keys, stops, end, rng)
    return plan


FULL, BUILD = ((4, 6), (8, 9), (14, 15), (21, 29)), (19, 21)      # 全合奏の小節、溜めの小節


def orchestra(out, L):
    """全合奏で加わるパート(ヴィオラ、チェンバロ)を、計画した和音から1/8で刻む。各小節の強さも返す。"""
    full = lambda t: any(a * L <= t < b * L for a, b in FULL)
    build = lambda t: BUILD[0] * L <= t < BUILD[1] * L
    def level(t):
        if full(t): return 1.0
        if build(t): return 0.68 + 0.2 * (t - BUILD[0] * L) / ((BUILD[1] - BUILD[0]) * L)
        return 0.74
    viola, cemb, last = [], [], 60
    end = out["bars"][-1]
    for t in range(0, end, 12):
        now = {n[2] % 12 for v in out["voices"] for n in v if n[0] <= t < n[0] + n[1]}
        tones = [p for p in range(12) if harmony.TONES[out["chords"][t // 24]][p]]
        safe = [p for p in tones if not any((p - q) % 12 in (1, 11) for q in now)]     # 鳴っている音と半音でぶつかる音は弾かない
        if not safe: continue
        if full(t) or (build(t) and t >= (BUILD[0] + 1) * L):
            c = [p for p in range(50, 70) if p % 12 in safe]
            last = min(c, key=lambda p: (abs(p - last), p)); viola.append([t, 12, last])
        if t % 24 == 0 or full(t) or build(t):
            cemb += [[t, 12, p] for p in range(55, 67) if p % 12 in safe]
    x = [p for p in range(12) if harmony.TONES[out["chords"][-1]][p]]
    viola.append([end, L, min((p for p in range(50, 70) if p % 12 in x), key=lambda p: abs(p - last))])
    cemb += [[end, L, p] for p in range(55, 67) if p % 12 in x]
    return viola, cemb, level, full


def score(out, L, path, bpm):
    viola, cemb, level, full = orchestra(out, L)
    out["viola"], out["cembalo"] = viola, cemb
    b, v2, v1 = out["voices"]
    # (音符, 楽器, 左右, 強さ, 長さの割合, 全合奏だけか, 移高)
    T = [(v1, 40, 38, 104, .92, 0, 0), (v2, 40, 90, 100, .92, 0, 0), (b, 42, 64, 104, .72, 0, 0), (viola, 41, 74, 88, .7, 0, 0), (cemb, 6, 60, 70, .8, 0, 0),
         (v1, 48, 30, 84, .85, 1, 0), (v2, 48, 98, 82, .85, 1, 0), (b, 43, 64, 100, .72, 1, -12)]
    def vlq(n):
        o = [n & 127]
        while n := n >> 7: o.append(n & 127 | 128)
        return bytes(reversed(o))
    trk = [b"\x00\xff\x51\x03" + (60_000_000 // bpm).to_bytes(3, "big") + b"\x00\xff\x2f\x00"]
    for ch, (ns, prog, pan, vel, cut, only, tr) in enumerate(T):
        ev = []
        for a, d, p in ns:
            if only and not full(a): continue
            k = level(a) * (1.08 if a % L == 0 else 1.0 if a % 24 == 0 else 0.93)
            ev += [(a * 20, 1, p + tr, max(1, min(127, int(vel * k)))), (int((a + d * (1 if d > 48 else cut)) * 20), 0, p + tr, 0)]
        o, t = bytes([0, 0xC0 | ch, prog, 0, 0xB0 | ch, 10, pan]), 0
        for a, on, p, w in sorted(ev):
            o += vlq(a - t) + bytes([(0x90 if on else 0x80) | ch, p, w]); t = a
        trk.append(o + b"\x00\xff\x2f\x00")
    open(path, "wb").write(b"MThd" + (6).to_bytes(4, "big") + bytes([0, 1, 0, len(trk), 1, 224]) + b"".join(b"MTrk" + len(t).to_bytes(4, "big") + t for t in trk))


def render(name):
    """MIDIをMP3にする。強弱を潰さないよう、全体を同じ倍率で最大音量に合わせる。"""
    subprocess.run(["fluidsynth", "-ni", "-q", "-g", "0.4", "-F", name + ".wav", "-r", "44100", "/usr/share/sounds/sf2/FluidR3_GM.sf2", name + ".mid"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    e = subprocess.run(["ffmpeg", "-i", name + ".wav", "-af", "volumedetect", "-f", "null", "-"], capture_output=True, text=True).stderr
    peak = float(e.split("max_volume:")[1].split("dB")[0])
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", name + ".wav", "-af", f"volume={-1 - peak}dB", "-b:a", "192k", name + ".mp3"], check=True)
    os.remove(name + ".wav")


if __name__ == "__main__":
    seed, major, N = int(sys.argv[1]), sys.argv[2] == "major", int(sys.argv[3]) if len(sys.argv) > 3 else 32
    torch.manual_seed(seed); t0 = time.time()
    songs = json.load(open(ROOT + "/data/trio.json"))
    m, vocab = load(ROOT + "/trio_harm_bach.pt", songs)
    bank = {x for s in songs for v in range(3) for _, x in motifs(s, v, 8)}
    wr, key, L = Writer(m, vocab), ([2, 7, 0, 5, 10] if major else [2, 9, 7, 4, 0])[seed % 5], 96
    head = [("KEY", key, int(major)), ("METER", "4/4")]
    for k in range(10):                     # 条件に合う主題が出るまで書き直す
        try:
            sub, st, n = subject(wr, head, key, major, L, bank)
            break
        except RuntimeError:
            if k == 9:
                raise
    plan = design(sub, st, key, major, L, np.random.default_rng(seed))
    out = decode(wr.write(head, plan, N), vocab)
    out.update(entries=plan.entries, subject=sub, stretto=st, seed=seed, N=N, chords=plan.chords, keys=plan.keys)
    # 固定した入りが全部そのまま鳴っているか
    miss = sum([e["t"] + a, d, p] not in out["voices"][e["v"]] for e in plan.entries for a, d, p in e["notes"])
    name = f"{ROOT}/out/run_{seed:02d}_{sys.argv[2]}"
    score(out, L, name + ".mid", 100); render(name); json.dump(out, open(name + ".json", "w"))
    print(f"seed {seed} N={N} 主題の候補{n} 主題{[(x[2], x[1]) for x in sub]} ストレッタ{st} 欠けた音{miss} 音数{[len(v) for v in out['voices']]} {time.time() - t0:.0f}秒", flush=True)
