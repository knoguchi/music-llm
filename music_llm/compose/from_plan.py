"""music_llm.models.plan のモデルで作曲する・測る。

使い方: python -m music_llm.compose.from_plan モデル make 出力名 "タグ;タグ | フレーズ" ...   |  python -m music_llm.compose.from_plan モデル eval "タグ;タグ" ...
"""
import sys
import numpy as np, torch
from music_llm.data.corpus import ROOT, NOTE0, POS0, VOCAB
from music_llm.models import form
from music_llm.models import plan
from music_llm.models.plan import *
from music_llm.models.form import PHRASE, SEP, THEME, END, NAMES, FIELDS
from music_llm.compose.sample import write, midi, render
from music_llm.data.meta import MAJ, MIN


def load(name):
    ck = torch.load(f"{ROOT}/{name}.pt", weights_only=True); m = Net(**ck["cfg"]).to(DEV); m.load_state_dict(ck["state"]); return m.eval()


def tagids(tags):
    t = {k.split(":")[0]: k for k in tags if k}; mt = t.pop("拍子", "拍子:?"); f = [n.split(":")[0] for n in NAMES[:FIELDS]]
    assert all(k in f and v in NAMES for k, v in t.items()) and mt in METERS, t
    return [form.TAG0 + (NAMES.index(t[k]) if k in t else i) for i, k in enumerate(f)] + [METER0 + METERS.index(mt)]


def plans(net, t, ph, n, new=2500, temp=1.0):
    h = t + ([PHRASE] + ph + [SEP] if ph else []) + [PLAN]; net.tags = torch.tensor([t] * n, device=DEV)
    return [o for o in write(net, [h] * n, min(new, LEN - len(h)), temp, stop=2)], len(h)


def parse(p):
    """筋書き → 小節ごとの (主題か, 密度, [(拍, 調, 長調か, 度数)])。"""
    out, key, q, th = [], None, 0, False
    for x in p:
        if x == THEME: th = True
        elif x == 3: out.append([th, None, []]); th = False; q = 0
        elif not out: continue
        elif LEV0 <= x < BEAT0: out[-1][1] = x - LEV0
        elif BEAT0 <= x < DEG0: q = x - BEAT0
        elif REL0 <= x < ABS0: key = x - REL0
        elif DEG0 <= x < FIG0: out[-1][2].append((q, key, HV[0][x - DEG0], False))
        elif x >= APP0 and out[-1][2]: a = out[-1][2][-1]; out[-1][2][-1] = (*a[:3], True)
    return out


def facts(p):
    b = parse(p); c = [y for x in b for y in x[2] if y[1] is not None]; k = [y[1] for y in c]
    if len(c) < 4: return None
    e = [y for i, y in enumerate(c) if i == 0 or y[1:] != c[i - 1][1:]]; d = [(a, z) for a, z in zip(e, e[1:]) if a[2] == "V" and not a[3] and a[1] == z[1]]
    L = np.array([x[1] or 0 for x in b])
    return dict(小節=len(b), 主調で終わる=k[-1] in (0, 12), 主和音で終わる=c[-1][2] in ("I", "i"), 転調あり=len(set(k)) > 1, 転調の数=sum(a != z for a, z in zip(k, k[1:])) / len(b) * 16,
                解決=np.mean([z[2] in ("I", "i") for _, z in d]) if d else np.nan, 短調=np.mean([y >= 12 for y in k]) > .5, 密度の幅=L.std())


def show(name, F):
    F = [f for f in F if f]
    print(f"  {name} {len(F)}曲 " + " ".join(f"{k}{np.median([f[k] for f in F]):.0f}" if k == "小節" else f"{k}{np.nanmean([f[k] for f in F]):.2f}" if k in ("転調の数", "密度の幅") else f"{k}{100 * np.nanmean([f[k] for f in F]):.0f}%" for k in F[0]), flush=True)


def compose(net, t, ph, temp=1.0):
    P, n = plans(net, t, ph, 1, temp=temp); p = P[0]; pl = p[n - 1:]; body = parse(pl); B = len(body); head = p[:n - 1]; song, bars = [1], 0; full = []
    while bars < B:
        seen = [x for b in full[-8:] for x in b] if full else []; pr = head + pl + ([] if pl[-1] == 2 else [2]) + [FULL] + seen
        o = write(net, [pr], min(LEN - len(pr), 3000), temp, stop=END)[0][len(pr):]; cs, pre = [], []
        for x in o:
            if x == THEME: pre = [x]
            elif x == 3: cs.append(pre + [3]); pre = []
            elif cs and x not in (1, 2, END, FULL, PLAN): cs[-1].append(x)
        if o and o[-1] != END and len(cs) > 1: cs = cs[:-1]
        if not cs: break
        full += cs[:B - bars]; bars = len(full)
        if o[-1] == END: break
    return dict(plan=pl, bars=body, full=full, song=[1] + [x for b in full for x in b if x < VOCAB] + [2], tags=t)


def reread(r):
    """できた音を分析器で読み直し、筋書きの調・度数とどれだけ合うか。"""
    from music_llm.models.analyse import Net as A, names, frames, WIN
    from music_llm.data.label_harmony import _bars
    ck = torch.load(ROOT + "/analyse.pt", weights_only=True); a = A(names(ck["V"])).to(DEV); a.load_state_dict(ck["state"]); a.eval(); bars = _bars(np.array(r["song"])); X, off = frames(bars); K, D = [], []
    with torch.no_grad():
        for i in range(0, len(X), WIN):
            x = torch.from_numpy(X[i:i + WIN])[None].to(DEV); o = a(x, torch.zeros(x.shape[:2], dtype=torch.bool, device=DEV)); K += o[0][0].argmax(-1).tolist(); D += o[1][0].argmax(-1).tolist()
    ok = okd = n = 0
    for b, c in enumerate(r["full"][:len(off) - 1]):
        q, k, d, seq = 0, None, None, {}
        for x in c:
            if BEAT0 <= x < DEG0: q = x - BEAT0
            elif ABS0 <= x < LEV0: k = x - ABS0
            elif DEG0 <= x < FIG0: seq[q] = (k, x - DEG0)
        cur = None
        for t in range(off[b], off[b + 1]):
            cur = seq.get((t - off[b]) // 2, cur) if (t - off[b]) % 2 == 0 else cur
            if cur: n += 1; ok += K[t] == cur[0]; okd += K[t] == cur[0] and D[t] == cur[1]
    return ok / max(n, 1), okd / max(n, 1)


KEYS = "ハ 嬰ハ ニ 変ホ ホ ヘ 嬰ヘ ト 変イ イ 変ロ ロ".split()


def story(r):
    """調の流れと主題の場所を1行で。"""
    h = next((x - HOME0 for x in r["plan"] if HOME0 <= x < REL0), 0); out, last = [], None
    for i, (th, l, c) in enumerate(r["bars"]):
        for _, k, *_ in c[:1]:
            if k is not None and k != last: out.append(f"{i + 1}:{KEYS[(h + k) % 12]}{'短' if k >= 12 else '長'}"); last = k
    return " ".join(out[:24]) + " 主題 " + str([i + 1 for i, b in enumerate(r["bars"]) if b[0]]) + " 密度 " + "".join(str(b[1]) for b in r["bars"][::4])


if __name__ == "__main__":
    net = load(sys.argv[1]); torch.manual_seed(int(sys.argv[2][4:] or 0) if sys.argv[2].startswith("make") else 0); d = None
    if sys.argv[2] == "eval":
        d = form.Songs(); rng = np.random.default_rng(0)
        for a in sys.argv[3:]:
            k = [x for x in a.split(";") if x]; t = tagids(k); P, n = plans(net, t, None, 48); print(f"[{a or 'なし'}] 最後まで書いた {sum(p[-1] == 2 for p in P)}/48"); show("書いた", [facts(p[n:]) for p in P if p[-1] == 2])
            I = [i for i in range(len(TAGS)) if all(x in [NAMES[j] for j in TAGS[i]] for x in k if not x.startswith("拍子"))]; I = [I[j] for j in rng.permutation(len(I))[:200]]; F = []
            for i in I:
                c = sample(i, d, LEN + 1, rng, True)
                if c: x = c[0].tolist(); F.append(facts(x[x.index(PLAN):x.index(FULL)]))
            show("本物  ", F)
    else:
        from music_llm.compose.from_phrase import spelled
        from music_llm.compose.from_tags import uses
        for i, a in enumerate(sys.argv[4:]):
            t, _, p = a.partition(" | "); ph = spelled(p) if p else None; r = compose(net, tagids(t.split(";")), ph); base = f"{ROOT}/out/{sys.argv[3]}_{i:02d}"; np.save(base + ".npy", np.array(r["song"])); midi(r["song"], base + ".mid"); render(base)
            k, dg = reread(r); m = [j for j, b in enumerate(r["full"]) if b[0] == THEME]
            print(f"{i} {a[:50]} | {len(r['full'])}/{len(r['bars'])}小節 筋書きどおりの調{100 * k:.0f}% 度数も{100 * dg:.0f}%" + (f" 旋律の一致{100 * uses(ph, r['song'], m)[0]:.0f}%" if ph else "") + "\n   " + story(r), flush=True)
