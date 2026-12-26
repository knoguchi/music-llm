"""人が付けたローマ数字分析(When in Rome)から、和声の骨格だけを書くモデル。音は出てこない。

1曲 = 長短調 拍子 | 小節 (位置 [転調先] 度数 転回・七 [借用])...   調はすべて主調からの距離で表す。
使い方: python -m music_llm.models.roman data | python -m music_llm.models.roman train ステップ数 | python -m music_llm.models.roman write 曲数
"""
import collections, glob, json, re, sys, zlib
import numpy as np
from music_llm.data.corpus import ROOT

DIR = ROOT + "/data/harmony/When-in-Rome/Corpus"
PC = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
KEY = re.compile(r"^([A-Ga-g])([#b\-]*):$")
FIG = re.compile(r"^([#b\-]*)(Cad|Ger|It|Fr|N|VII|VI|IV|V|III|II|I|vii|vi|iv|v|iii|ii|i)([o%ø°+]*)(\d*)(.*)$")


def chord(w):
    w = re.sub(r"\[[^\]]*\]", "", w); a, *ap = w.split("/")
    if len(ap) and a.endswith("ø"): pass
    m = FIG.match(a)
    if not m: return None
    acc, num, q, fig, _ = m.groups(); q = q.replace("ø", "%").replace("°", "o")[:1]
    out = [f"{acc.replace('-', 'b')}{num}{q}"]
    if fig: out.append("fig" + fig[:3])
    if ap: 
        t = re.match(r"^[#b\-]*[ivIV]+[o%]?", ap[-1]); 
        if t: out.append("/" + t.group(0).replace("-", "b"))
    return out


def read(path, numbered=False):
    """[(小節, [(拍, 調, 和音)])], 拍子, 主調"""
    bars, home, key, meter, bad, n = [], None, None, "4/4", 0, 0; at = {}
    for ln in open(path, encoding="utf-8", errors="ignore"):
        ln = ln.strip()
        if ln.lower().startswith("time signature"): 
            if not bars: meter = ln.split(":")[1].strip()
            continue
        r = re.match(r"^m(\d+)(?:-(\d+))?\s*=\s*m(\d+)(?:-(\d+))?", ln)
        if r:                                                            # 繰り返しの略記を開く
            a, b, c, d = (int(x) if x else None for x in r.groups()); b, d = b or a, d or c
            for k in range(b - a + 1):
                if c + k in at: at[a + k] = at[c + k]; bars.append(at[a + k])
            continue
        r = re.match(r"^m(\d+)([a-z]?|var\d+)\s+(.*)$", ln)
        if not r or r.group(2).startswith("var"): continue
        ev, beat = [], 1.0
        for w in r.group(3).split():
            if re.match(r"^b\d+(\.\d+)?$", w): beat = float(w[1:]); continue
            k = KEY.match(w)
            if k:
                key = ((PC[k.group(1).upper()] + k.group(2).count("#") - k.group(2).count("b") - k.group(2).count("-")) % 12, k.group(1).isupper()); home = home or key; continue
            if w.strip("|:") == "": continue
            c = chord(w); n += 1
            if c is None or key is None: bad += 1; continue
            ev.append((beat, key, c))
        m = int(r.group(1))
        while bars and at and m > max(at) + 1 and m - max(at) < 9: at[max(at) + 1] = []; bars.append([])   # 書かれていない小節は和音が続く
        at[m] = ev; bars.append(ev)
    return (bars, meter, home, bad, n, at) if numbered else (bars, meter, home, bad, n)


def words(bars, meter, home):
    out, key = ["長調" if home[1] else "短調", "拍子" + meter], home
    name = lambda k: f"{(k[0] - home[0]) % 12}{'長' if k[1] else '短'}"
    for b in bars:
        out += ["|", "今" + name(b[0][1] if b and b[0][0] == 1 else key)]     # どの小節にも、主調から見た今の調を書く
        if b and b[0][0] == 1: key = b[0][1]
        for beat, k, c in b:
            out.append(f"b{round(beat * 2) / 2:g}")
            if k != key: out.append("→" + name(k)); key = k
            out += c
    return out + ["終"]


def load_all():
    P = []; bad = n = 0
    for f in sorted(glob.glob(DIR + "/**/analysis.txt", recursive=True)):
        b, m, h, x, y = read(f); bad += x; n += y
        if h and len(b) >= 8 and sum(map(len, b)) >= 12: P.append((f[len(DIR) + 1:-13], words(b, m, h)))
    return P, bad, n


def facts(ws):
    """曲ごとの転調と解決。"""
    keys, cur, tl, prev, dom, res = [], "0" + ws[0][0], [], None, 0, 0
    first = cur
    chords = []
    for i, w in enumerate(ws):
        if w[0] in "→今":
            if w[1:] != cur: cur = w[1:]; keys.append(cur)
        elif FIG.match(w) and not w.startswith(("fig", "b1", "b2", "b3", "b4", "b5", "b6")): 
            nxt = ws[i + 1:i + 3]; chords.append((w, cur, any(z.startswith("/") for z in nxt[:2] if not re.match(r"^b\d", z))))
    for (a, k, s), (b, k2, _) in zip(chords, chords[1:]):
        if a == "V" and not s and k == k2 and b != "V": dom += 1; res += b in ("I", "i")
    bars = ws.count("|")
    return dict(転調あり=bool(keys), 主調に戻って終わる=cur == first, 主和音で終わる=bool(chords) and chords[-1][0] in ("I", "i"), 転調の数=len(keys) / bars * 16, 属和音の解決=res / dom if dom else np.nan, 小節=bars, 和音=len(chords) / bars)


def show(name, L):
    F = [facts(w) for w in L]; print(f"{name:10s}{len(L):4d}曲 " + "  ".join(f"{k} {np.nanmedian([f[k] for f in F]):.0f}" if k == "小節" else f"{k} {np.nanmean([f[k] for f in F]):.1f}" if k in ("転調の数", "和音") else f"{k} {100 * np.nanmean([f[k] for f in F]):.0f}%" for k in F[0]), flush=True)


if __name__ == "__main__":
    P, bad, n = load_all(); C = collections.Counter(w for _, ws in P for w in ws); V = ["詰"] + [w for w, c in C.most_common() if c >= 5]; ix = {w: i for i, w in enumerate(V)}
    held = [zlib.crc32(p.encode()) % 12 == 0 for p, _ in P]; enc = lambda ws: [ix[w] for w in ws if w in ix]
    if sys.argv[1] == "data":
        print(len(P), "曲", sum(ws.count("|") for _, ws in P), "小節", sum(len(ws) for _, ws in P), "語", "語彙", len(V), f"(全{len(C)}) 読めない和音 {bad}/{n}", "検証", sum(held)); print(" ".join(next(ws for p, ws in P if "K279/1" in p)[:90])); show("本物", [w for _, w in P])
        sys.exit()
    import math, torch, torch.nn.functional as F_
    from music_llm.models.gpt import GPT, DEV, groups
    from music_llm.compose.sample import write
    torch.manual_seed(0); CT = 1536
    if sys.argv[1] == "train":
        tr = [enc(ws) for (p, ws), h in zip(P, held) if not h]; va = [enc(ws)[:CT + 1] for (p, ws), h in zip(P, held) if h]; m = GPT(d=192, layers=4, h=6, p=.3, vocab=len(V)).to(DEV); opt = groups(m, 1e-3); S = int(sys.argv[2]); rng = np.random.default_rng(0); best = 9
        w = np.array([min(len(x), CT) for x in tr], float); w /= w.sum()
        def L(B):
            X = torch.zeros(len(B), max(map(len, B)), dtype=torch.long)
            for i, b in enumerate(B): X[i, :len(b)] = torch.tensor(b)
            X = X.to(DEV)
            with torch.autocast(DEV, dtype=torch.bfloat16): g = m(X[:, :-1])
            return F_.cross_entropy(g.float().flatten(0, 1), X[:, 1:].flatten(), ignore_index=0)
        for i in range(1, S + 1):
            B = []
            for k in rng.choice(len(tr), 24, p=w):
                x = tr[k]; a = 0 if len(x) <= CT or rng.random() < .5 else int(rng.integers(0, len(x) - CT)); B.append(x[a:a + CT + 1])
            for g in opt.param_groups: g["lr"] = 1e-3 * min(i / 100, .02 + .98 * .5 * (1 + math.cos(math.pi * i / S)))
            l = L(B); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
            if i % 100 == 0 or i == S:
                m.eval()
                with torch.no_grad(): v = np.average([L([x]).item() for x in va], weights=[len(x) for x in va])
                m.train(); print(f"{i}/{S} 学習{l.item():.3f} 検証{v:.3f}", flush=True)
                if v < best: best = v; torch.save(dict(state=m.state_dict(), cfg=m.cfg, words=V, val=float(v), step=i), ROOT + "/roman.pt")
    else:
        ck = torch.load(ROOT + "/roman.pt", weights_only=True); m = GPT(**ck["cfg"]).to(DEV); m.load_state_dict(ck["state"]); m.eval(); V = ck["words"]; ix = {w: i for i, w in enumerate(V)}; N = int(sys.argv[2]); print("最良", ck["step"], round(float(ck["val"]), 3))
        W = [[V[k] for k in o] for t in ("長調", "短調") for o in write(m, [[ix[t]]] * N, 1800, 1.0, stop=ix["終"])]
        # 同じ語の出やすさだけで並べたもの(文脈なし)を物差しにする
        show("本物", [w for _, w in P]); show("書いた", W); print("終わりまで", sum(w[-1] == "終" for w in W), "/", len(W))
        g = collections.Counter(tuple(ws[i:i + 40]) for p, ws in P for i in range(len(ws) - 39)); q = [tuple(w[i:i + 40]) in g for w in W for i in range(len(w) - 39)]
        print(f"40語続けて既存の分析と同じ所 {100 * np.mean(q):.0f}%")
        for w in (W[0], W[N]): print("\n" + " ".join(w[:170]))
        json.dump(W, open(ROOT + "/out/roman.json", "w"), ensure_ascii=False)
