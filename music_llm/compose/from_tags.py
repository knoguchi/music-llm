"""タグとフレーズを渡して曲を書かせる。骨格→中間→細部。

使い方: python -m music_llm.compose.from_tags モデル 出力名 "タグ;タグ | フレーズ" ...      例: "作曲者:chopin;曲種:ワルツ;星:4以上 | 4/4 -:2 E5:.5 F5:.5 E5:.5 D5:.5 | E5:4"
        python -m music_llm.compose.from_tags モデル eval
"""
import collections, sys
import numpy as np, torch
from music_llm.data.corpus import ROOT, NOTE0, POS0, G, decode, bar_length
from music_llm.models.form import *
from music_llm.compose.sample import load, write, midi, render


def head(tags, ph):
    t = {k.split(":")[0]: k for k in tags}; ix = {n: i for i, n in enumerate(NAMES)}
    f = [n.split(":")[0] for n in NAMES[:FIELDS]]; assert all(k in f and v in ix for k, v in t.items()), t
    return [TAG0 + ix[t[k]] if k in t else TAG0 + i for i, k in enumerate(f)] + ([PHRASE] + ph + [SEP] if ph else [])


def cells(ids):
    """小節ごとに切る (THEME はその小節の先頭に付ける)。"""
    out, pre = [], []
    for x in ids:
        if x == THEME: pre = [THEME]
        elif x == 3: out.append(pre + [3]); pre = []
        elif out and x < VOCAB and x not in (1, 2): out[-1].append(x)
    return out


def outline(net, h, temp):
    o = write(net, [h + [SKEL, 1]], LEN - len(h) - 2, temp, stop=END)[0][len(h) + 2:]
    j = o.index(MIDL) if MIDL in o else len(o)
    return cells(o[:j]), cells(o[j + 1:]), 2 in o[:j]


def flesh(net, h, mid, ended, temp):
    """中間に肉を付ける。長い曲は、前の4小節を見せながら続きを書かせる。"""
    full, B = [], len(mid); a = 0
    while len(full) < B:
        a = max(0, len(full) - 4) if full else 0; z, n = a, len(h) + 8
        while z < B and n + len(mid[z]) * 3.2 < LEN: n += len(mid[z]) * 3.2; z += 1      # 細部は中間のおよそ2倍
        seen = [t for c in full[a:] for t in c]
        p = h + [MIDL] + ([1] if a == 0 else []) + [t for c in mid[a:z] for t in c] + ([2] if z == B and ended else []) + [FULL] + seen
        o = write(net, [p], min(LEN - len(p), 3000), temp, stop=END)[0][len(p):]
        c = cells(o)[:z - len(full)]
        if not c: break
        full += c
    return full


def compose(net, tags, ph, temp=1.0):
    h = head(tags, ph); sk, md, ended = outline(net, h, temp); fl = flesh(net, h, md, ended, temp)
    return dict(skel=sk, mid=md, full=fl, ended=ended, song=[1] + [t for c in fl for t in c if t != THEME] + [2])


def beats(cs):
    q = [-(-(max(t - POS0 for t in c if POS0 <= t < NOTE0) + 1) // G) for c in cs if any(POS0 <= t < NOTE0 for t in c)]
    return bar_length(q) if q else 0


def recur(cs, far=8):
    """8小節以上離れた所に、同じ骨格の小節がある割合。"""
    k = [tuple(t // 2 for t in c if NOTE0 <= t < VOCAB) for c in cs]; at = collections.defaultdict(list)
    for i, x in enumerate(k): at[x].append(i)
    return float(np.mean([len(x) > 0 and any(abs(i - j) >= far for j in at[x]) for i, x in enumerate(k)])) if k else 0


def uses(ph, song, marks):
    """フレーズの打鍵が、THEMEの付いた小節で何割そろうか(移調可)。"""
    line = lines(split(song)); P = lines(split(ph)); x = [(j, q, p) for j, b in enumerate(P) for q, p in b]; best = 0; hit = 0
    for k in marks:
        c = collections.Counter(dict(line[k + j]).get(q, 999) - p for j, q, p in x if k + j < len(line)); v = max((n for d, n in c.items() if d < 200), default=0) / len(x)
        best = max(best, v); hit += v >= .7
    return best, hit


def report(r, ph=None):
    m = [i for i, c in enumerate(r["skel"]) if c[0] == THEME]; mf = [i for i, c in enumerate(r["full"]) if c[0] == THEME]
    s = f"{len(r['full'])}/{len(r['skel'])}小節 {beats(r['mid'])}拍子 {'終止まで' if r['ended'] else '途中'} 8小節以上あとに戻る小節{100 * recur(r['skel']):.0f}%"
    return s + (f" 主題の小節{[i + 1 for i in m][:12]} 旋律の一致{100 * uses(ph, r['song'], mf)[0]:.0f}%" if ph else "")


if __name__ == "__main__":
    net, ck = load(sys.argv[1]); torch.manual_seed(0); np.random.seed(0)
    if sys.argv[2] == "eval":
        d = Songs(); rng = np.random.default_rng(3); part = sys.argv[3]
        if part == "tag":                                                # 同じタグで何曲か書かせ、骨格だけを見る
            for t in sys.argv[4:]:
                R = [outline(net, head([k for k in t.split(";") if k], None), 1.0) for _ in range(10)]
                T = [i for i in range(len(TAGS)) if all(k in [NAMES[j] for j in TAGS[i]] for k in t.split(";") if k)][:400]
                real = [thin(split(d.song(i))) for i in T]
                print(f"[{t or 'なし'}] 3拍子: 書いた曲{100 * np.mean([beats(m) in (3, 6) for _, m, _ in R]):.0f}% 本物{100 * np.mean([beats(m) in (3, 6) for _, m in real]):.0f}%  小節数の中央: {int(np.median([len(s) for s, _, _ in R]))} / {int(np.median([len(s) for s, _ in real]))}  あとで戻る小節: {100 * np.mean([recur(s) for s, _, _ in R]):.0f}% / {100 * np.mean([recur(s) for s, _ in real]):.0f}%  終止まで{sum(e for _, _, e in R)}/10", flush=True)
        else:
            B, H, N = [], [], []
            for i in rng.permutation(d.val)[:200]:
                b = split(d.song(i))
                if not 12 <= len(b) <= 70: continue
                ph, m = pick(b, lines(b), rng)
                if ph is None: continue
                r = compose(net, [NAMES[k] for k in TAGS[i] if k >= FIELDS], ph); mf = [k for k, c in enumerate(r["full"]) if c[0] == THEME]; v, h = uses(ph, r["song"], mf)
                B.append(v); H.append((h, len(m))); N.append(len(r["full"]) == len(r["skel"]))
                if len(B) == 8: break
            print("旋律の一致", np.round(B, 2).tolist(), "主題が鳴る回数 (書いた曲, 本物)", H, "骨格と小節数が合う", f"{sum(N)}/{len(N)}", flush=True)
    else:
        from music_llm.compose.from_phrase import spelled
        for i, a in enumerate(sys.argv[3:]):
            t, _, p = a.partition(" | "); ph = spelled(p) if p else None
            r = compose(net, [k for k in t.split(";") if k], ph); base = f"{ROOT}/out/{sys.argv[2]}_{i:02d}"
            np.save(base + ".npy", np.array(r["song"])); midi(r["song"], base + ".mid"); render(base); print(i, a[:60], report(r, ph), flush=True)
