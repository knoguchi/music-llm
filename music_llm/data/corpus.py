"""MIDIの楽譜を「音ごとのID」の列にする。音楽の規則は何も入れない。

ID:  0 PAD  1 BOS  2 EOS  3 BAR
     4..99     POS  小節の頭からの位置 (1拍の1/12刻み、最大8拍)
     100..275  NOTE (88鍵 × サスティーン/アタック)
鳴っている音が変わる時刻ごとに POS を書き、その時点で鳴っている音を全部、低い順に並べる。音が無ければ休み。
"""
import os, collections, csv, sys, tarfile, zlib
from multiprocessing import Pool
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
POS0, NOTE0, VOCAB, G = 4, 100, 276, 12


def note(p, attack):
    return NOTE0 + 2 * (p - 21) + attack


def encode(notes, sigs, tpq):
    """notes = [(開始, 終わり, 音高)] tick単位、sigs = [(時刻, 1小節の長さ)] を1/12拍に丸めて列にする。"""
    r = lambda t: (t * G * 2 + tpq) // (2 * tpq)
    on, off = collections.defaultdict(set), collections.defaultdict(set)
    last = {}
    for a, b, p in sorted(notes):
        a = r(a); b = max(a + 1, r(b))
        if p in last and last[p][0] == a:                     # 同じ時刻の重なりは長い方
            b = max(b, last[p][1])
        elif p in last and last[p][1] > a:                    # 鳴っている間の打ち直しは、長い方の終わりまで
            off[last[p][1]].discard(p); b = max(b, last[p][1])
        if p in last and last[p][0] == a:
            off[last[p][1]].discard(p)
        on[a].add(p); off[b].add(p); last[p] = (a, b)
    end = max(off)
    sigs = [(r(t), l) for t, l in sigs] or [(0, 4 * G)]
    if sigs[0][0] > 0:
        sigs.insert(0, (0, 4 * G))
    bars, t, i, n = [], 0, 0, 0
    while t < end:
        while i + 1 < len(sigs) and sigs[i + 1][0] <= t:
            i += 1
        n = t + sigs[i][1]
        if i + 1 < len(sigs) and t < sigs[i + 1][0] < n:
            n = sigs[i + 1][0]
        bars.append(t); t = n
    out, live, k = [1], set(), 0
    for t in sorted(set(on) | {x for x in off if off[x]} | {0}):
        if t >= end and t == n:                       # 最後が小節の終わりなら書かない。途中で終わるなら休みとして書く
            break
        while k < len(bars) and bars[k] <= t:
            out.append(3); k += 1
        live = (live - off.get(t, set())) | on.get(t, set())
        if t - bars[k - 1] >= 96:
            return None
        out.append(POS0 + t - bars[k - 1])
        out += [note(p, int(p in on.get(t, ()))) for p in sorted(live)]
    return out + [2], len(bars)


def bar_length(m):
    """小節ごとの「最後に音が変わる拍」から小節の長さを推す: 9割の小節が収まる長さ。"""
    return sorted(m)[int(0.9 * (len(m) - 1))] if m else 48


def decode(ids, lens=()):
    """列 → [(開始, 終わり, 音高)] (1/12拍単位)。小節の長さは次の小節までの最大位置から決める。
    lens = 長さの分かっている冒頭の小節 (弱起や拍子の変わり目)。"""
    ids = [int(x) for x in ids]
    bars, cur = [], None
    for x in ids:
        if x == 3:
            cur = []; bars.append(cur)
        elif cur is not None and POS0 <= x < NOTE0:
            cur.append([x - POS0, []])
        elif cur and x >= NOTE0:
            cur[-1][1].append(((x - NOTE0) // 2 + 21, (x - NOTE0) % 2))
    # 小節の長さ: 拍単位に切り上げた最大位置の最頻値
    m = [-(-(b[-1][0] + 1) // G) * G for b in bars if b]
    L = bar_length(m)
    out, live, t0 = [], {}, 0
    for j, b in enumerate(bars):
        for q, ns in b:
            t, now = t0 + q, {}
            for p, a in ns:
                if a == 0 and p in live:
                    now[p] = live.pop(p)
                else:
                    now[p] = t
            out += [(a, t, p) for p, a in live.items()]
            live = now
        t0 += lens[j] if j < len(lens) else max(L, -(-(b[-1][0] + 1) // G) * G if b else 0)
    out += [(a, t0, p) for p, a in live.items()]
    return sorted(x for x in out if x[1] > x[0]), L


def one(job):
    from symusic import Score
    name, data = job
    try:
        s = Score.from_midi(data)
        ns = [(n.start, n.end, n.pitch) for t in s.tracks if not t.is_drum for n in t.notes if 21 <= n.pitch <= 108 and n.end > n.start]
        if len(ns) < 60:
            return name, "短い"
        sig = [(x.time, 4 * G * x.numerator // x.denominator) for x in s.time_signatures]
        e = encode(ns, sig, s.ticks_per_quarter)
        if e is None:
            return name, "小節が長すぎる"
        ids, bars = e
        if bars < 8:
            return name, "短い"
        nn = sum(x >= NOTE0 for x in ids); st = sum(POS0 <= x < NOTE0 for x in ids)
        if nn / st < 1.5:
            return name, "単旋律"
        if len(ids) > 30000:
            return name, "長すぎる"
        return name, np.array(ids, np.uint16)
    except Exception as e:
        return name, "読めない " + type(e).__name__


if __name__ == "__main__":
    # 使い方: corpus.py 出力名 [星の下限]
    name, stars, limit = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0, 10**9
    csv.field_size_limit(10**9)
    want = {}
    for x in csv.DictReader(open(ROOT + "/data/pdmx/PDMX.csv", encoding="utf-8")):
        if x["subset:no_license_conflict"] == "True" and x["subset:deduplicated"] == "True":
            if stars and float(x["rating"] or 0) < stars:
                continue
            who = (x["composer_name"] + " " + x["artist_name"] + " " + x["title"]).lower()
            js = "bach" in who and not any(k in who for k in ("c.p.e", "cpe", "carl phil", "johann christian", "j.c. bach", "offenbach", "w.f.", "friedemann", "bacharach"))
            want[x["mid"].lstrip("./").removesuffix(".mid").removesuffix(".mi").split("/")[-1]] = js
    print("対象", len(want), "うちバッハ", sum(want.values()), flush=True)

    def jobs():
        n = 0
        with tarfile.open(ROOT + "/data/pdmx/mid.tar.gz", "r|gz") as t:
            for m in t:
                k = m.name.split("/")[-1].removesuffix(".mid")
                if m.isfile() and k in want and m.size < 3_000_000:
                    yield k, t.extractfile(m).read(); n += 1
                    if n >= limit: return
    why, parts, meta = collections.Counter(), [], []
    with Pool(14) as p:
        for k, r in p.imap_unordered(one, jobs(), chunksize=32):
            if isinstance(r, str): why[r] += 1
            else: parts.append(r); meta.append((len(r), want[k], zlib.crc32(k.encode()) % 100 == 0, k))
    np.savez(f"{ROOT}/data/pdmx/{name}.npz", key=np.array([m[3] for m in meta]), ids=np.concatenate(parts), size=np.array([m[0] for m in meta]), bach=np.array([m[1] for m in meta]), val=np.array([m[2] for m in meta]))
    n = np.array([m[0] for m in meta])
    print("採用", len(n), "トークン", n.sum(), "長さ中央", int(np.median(n)), "90%", int(np.percentile(n, 90)), "バッハ", sum(m[1] for m in meta), "検証", sum(m[2] for m in meta), "除外", dict(why), flush=True)
