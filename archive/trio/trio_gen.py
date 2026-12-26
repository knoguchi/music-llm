"""3声部の曲を書き、MIDIにして、本物と比べる。使い方: python -m archive.trio.trio_gen モデル 出力名 [曲数]"""
import collections, json, random, struct, sys, time
import torch
from archive.trio.trio import Trio, Vocab, split, bar_len, CTX, DEV, ROOT, LO, P

DEG = [0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6]


def decode(ids, vocab):
    toks = [vocab.v[i] for i in ids]
    s = dict(key=toks[0][1], major=bool(toks[0][2]), meter=toks[1][1], bars=[], voices=[[], [], []])
    L, start, now, note = bar_len(s["meter"]), None, 0, None
    for t in toks[2:]:
        if t in ("EOS", "PAD"):
            break
        if t == "BAR":
            start = 0 if start is None else start + L
            s["bars"].append(start)
        elif t[0] == "POS":
            now = start + t[1]
        elif t[0] == "NOTE":
            note = t
        elif note:
            s["voices"][note[1]].append([now, t[1], note[2]]); note = None
    return s


@torch.no_grad()
def write(model, vocab, heads, max_len=CTX, temp=0.95, top_p=0.95, max_bars=60):
    n, V, N0 = len(heads), len(vocab.v), vocab.note0
    kind = [t if isinstance(t, str) else t[0] for t in vocab.v]
    base = {k: torch.tensor([x == k for x in kind]) for k in ("EOS", "BAR", "POS", "DUR", "NOTE")}
    posv = torch.tensor([t[1] if k == "POS" else -1 for t, k in zip(vocab.v, kind)])
    x = torch.tensor([[vocab.id[h[0]], vocab.id[h[1]]] for h in heads], device=DEV)
    L = [bar_len(h[1][1]) for h in heads]
    # 曲ごとの状態。cur = 声部→(今の音高, 終わり)、old = 1つ前の音高
    st = [dict(bar=-1, now=None, prev="HEAD", v=-1, last=[None] * 3, busy=[0] * 3, fresh={}, before=[None] * 3, done=False) for _ in heads]
    while x.shape[1] < max_len and not all(s["done"] for s in st):
        with torch.autocast(DEV, dtype=torch.bfloat16):
            lg = model(x)[:, -1].float().cpu() / temp
        ok = torch.zeros(n, V, dtype=torch.bool)
        for i, s in enumerate(st):
            if s["done"]:
                ok[i, 0] = True; continue
            t0 = s["bar"] * L[i]
            if s["prev"] == "HEAD":
                ok[i] = base["BAR"]; continue
            if s["prev"] == "NOTE":
                ok[i] = base["DUR"]; continue
            if s["prev"] in ("BAR", "DUR"):
                cur = -1 if s["prev"] == "BAR" else s["now"] - t0
                m = (posv > cur) & (posv < L[i])
                free = min(s["busy"]) - t0            # どの声部も空いていない時刻には音を置けない
                ok[i] = m & (posv >= free)
                ok[i] |= base["BAR"] if s["bar"] + 1 < max_bars else base["EOS"]
                if s["bar"] >= 7:
                    ok[i] |= base["EOS"]
            if s["prev"] in ("POS", "DUR"):
                for v in range(s["v"] + 1, 3):
                    if s["busy"][v] > s["now"]:
                        continue
                    a, b = N0 + v * P, N0 + (v + 1) * P
                    ok[i, a:b] = True
                    # 同時に動く声部どうしの連続1・5・8度を外す
                    if s["last"][v] is not None:
                        for u, (o, q) in s["fresh"].items():
                            if o is None or o == q:
                                continue
                            i0 = abs(s["last"][v] - o) % 12
                            if i0 in (0, 7):
                                for p in range(LO, LO + P):
                                    if p != s["last"][v] and abs(p - q) % 12 == i0:
                                        ok[i, a + p - LO] = False
        p, o = lg.masked_fill(~ok, -1e9).softmax(-1).sort(-1, descending=True)
        p[p.cumsum(-1) - p > top_p] = 0
        t = o.gather(1, torch.multinomial(p, 1))
        x = torch.cat([x, t.to(DEV)], 1)
        for i, (s, k) in enumerate(zip(st, t[:, 0].tolist())):
            if s["done"]:
                continue
            w, g = vocab.v[k], kind[k]
            if g == "EOS":
                s["done"] = True
            elif g == "BAR":
                s["bar"] += 1
            elif g == "POS":
                s["now"], s["v"], s["fresh"] = s["bar"] * L[i] + w[1], -1, {}
            elif g == "NOTE":
                s["v"] = w[1]; s["fresh"][w[1]] = (s["last"][w[1]], w[2]); s["last"][w[1]] = w[2]
            elif g == "DUR":
                s["busy"][s["v"]] = s["now"] + w[1]
            s["prev"] = g
    return [dict(decode(r, vocab), finished=s["done"]) for r, s in zip(x.tolist(), st)]


def motifs(s, v, n):
    """声部vの連続n音。(開始, (段数の動き, 長さ)) 。別の高さに移った形も同じになる。"""
    k = s["key"] - (0 if s["major"] else 9)
    d = [(a, 7 * ((p - k) // 12) + DEG[(p - k) % 12], l) for a, l, p in s["voices"][v]]
    out = []
    for i in range(len(d) - n + 1):
        w = d[i:i + n]
        if len({x[1] for x in w}) < 3:            # 同音連打や2音の往復は数えない
            continue
        out.append((w[0][0], tuple((b[1] - a[1], a[2]) for a, b in zip(w, w[1:]))))
    return out


def talk(songs, n=6, within=2):
    """動機の再現。掛け合い = 片方のVnの動機が2小節以内にもう片方に現れる割合、再現 = 曲中のどこかにまた現れる割合。"""
    rng = random.Random(0)
    M = [[motifs(s, v, n) for v in (1, 2)] for s in songs]
    c = collections.Counter()
    for k, s in enumerate(songs):
        L = bar_len(s["meter"]) * within
        other = {m for x in M[rng.choice([j for j in range(len(songs)) if j != k])] for _, m in x}
        for a, b in ((0, 1), (1, 0)):
            pos = collections.defaultdict(list); mine = collections.defaultdict(list)
            for t, m in M[k][b]: pos[m].append(t)
            for t, m in M[k][a]: mine[m].append(t)
            for t, m in M[k][a]:
                c["n"] += 1
                c["talk"] += any(0 < q - t <= L for q in pos[m])
                c["back"] += len(mine[m]) > 1 or bool(pos[m])
                c["chance"] += m in other
    f = lambda x: f"{100 * c[x] / max(c['n'], 1):.0f}%"
    return f"{n}音の動機: 掛け合い{f('talk')} 曲中で再現{f('back')} (他曲に一致{f('chance')})"


def copied(s, bank, n):
    """学習曲と、動き・長さがn音続けて同じ部分に入る音の割合。"""
    hit = tot = 0
    for v in range(3):
        w = motifs(s, v, n); tot += len(w); hit += sum(m in bank for _, m in w)
    return hit, tot


def midi(s, path, bpm):
    def vlq(n):
        b = [n & 127]
        while n := n >> 7:
            b.append(n & 127 | 128)
        return bytes(reversed(b))
    trk = [b"\x00\xff\x51\x03" + struct.pack(">I", 60_000_000 // bpm)[1:] + b"\x00\xff\x2f\x00"]
    for ch, (v, prog, pan, vel) in enumerate(((2, 40, 34, 92), (1, 40, 94, 88), (0, 42, 64, 84), (0, 6, 64, 58))):
        ev = []
        for a, d, p in s["voices"][v]:
            ev += [(a * 20, 1, p), ((a + d) * 20 - min(12, d * 2), 0, p)]
        o, t = bytes([0, 0xC0 | ch, prog, 0, 0xB0 | ch, 10, pan]), 0
        for a, on, p in sorted(ev):
            o += vlq(a - t) + bytes([(0x90 if on else 0x80) | ch, p, vel if on else 0]); t = a
        trk.append(o + b"\x00\xff\x2f\x00")
    open(path, "wb").write(b"MThd" + struct.pack(">IHHH", 6, 1, len(trk), 480) + b"".join(b"MTrk" + struct.pack(">I", len(t)) + t for t in trk))


def report(name, songs, banks):
    print(name, f"{len(songs)}曲 平均{sum(len(s['bars']) for s in songs) / len(songs):.0f}小節")
    for n in (4, 6, 10):
        print("  ", talk(songs, n))
    for b, bank in banks.items():
        h = [copied(s, bank, 10) for s in songs]
        print(f"   {b}と10音続けて同じ {100 * sum(a for a, _ in h) / max(1, sum(t for _, t in h)):.1f}%")
    sys.stdout.flush()


def load(path, songs):
    ck, vocab = torch.load(path, weights_only=True), Vocab(songs)
    m = Trio(len(vocab.v), vocab.note0, **ck["cfg"]).to(DEV); m.load_state_dict(ck["state"]); m.eval()
    return m, vocab


if __name__ == "__main__":
    songs = json.load(open(ROOT + "/data/trio.json"))
    train, val, bach = split(songs)
    if sys.argv[1] == "check":
        vocab = Vocab(songs); bad = 0
        for s in songs:
            d = decode(vocab.encode(s), vocab)
            for a, b in zip(s["voices"], d["voices"]):
                bad += [x[1:] for x in a] != [x[1:] for x in b]
        print("符号化して戻すと音高・長さが変わる声部", bad)
        bank = {m for s in train for v in range(3) for _, m in motifs(s, v, 10)}
        report("検証曲", val, {"学習曲": bank}); report("BWV1043", bach, {"学習曲": bank})
        sys.exit()
    m, vocab = load(sys.argv[1], songs)
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    heads = [(("KEY", 2, 0), ("METER", "4/4")), (("KEY", 2, 0), ("METER", "3/4")), (("KEY", 5, 1), ("METER", "12/8")), (("KEY", 7, 1), ("METER", "4/4"))]
    torch.manual_seed(0); t0 = time.time()
    out = write(m, vocab, [heads[i % 4] for i in range(n)], temp=float(sys.argv[4]) if len(sys.argv) > 4 else 0.95)
    banks = {"学習曲": {x for s in train for v in range(3) for _, x in motifs(s, v, 10)},
             "BWV1043": {x for s in bach for v in range(3) for _, x in motifs(s, v, 10)}}
    report(f"{sys.argv[1]} ({time.time() - t0:.0f}秒)", out, banks)
    print("   終止まで到達", sum(s["finished"] for s in out), "/", n, " 主音の低音で終わる", sum(bool(s["voices"][0]) and s["voices"][0][-1][2] % 12 == s["key"] for s in out))
    json.dump(out, open(f"{ROOT}/out/{sys.argv[2]}.json", "w"))
    for i, s in enumerate(out):
        midi(s, f"{ROOT}/out/{sys.argv[2]}_{i:02d}.mid", {"4/4": 88, "3/4": 100, "12/8": 60}[s["meter"]])
