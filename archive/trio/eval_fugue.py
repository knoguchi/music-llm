"""主題の入りを固定して書いた曲を、本物の3声の曲と比べる。使い方: python -m archive.trio.eval_fugue"""
import collections, glob, json
from archive.trio.trio import ROOT, split, bar_len
from archive.trio.trio_gen import motifs, talk, copied


def sound(v, t):
    return next((n[2] for n in v if n[0] <= t < n[0] + n[1]), None)


def dissonance(songs):
    """拍の頭で同時に鳴る2声が 2度・7度・増4度 になる割合。"""
    bad = tot = 0
    for s in songs:
        end = max(n[0] + n[1] for v in s["voices"] for n in v)
        now = [dict() for _ in range(3)]
        for k, v in enumerate(s["voices"]):
            for a, d, p in v:
                for t in range(-(-a // 24) * 24, a + d, 24):
                    now[k][t] = p
        for t in range(0, end, 24):
            x = [n[t] for n in now if t in n]
            for i in range(len(x)):
                for j in range(i):
                    tot += 1; bad += abs(x[i] - x[j]) % 12 in (1, 2, 6, 10, 11)
    return 100 * bad / tot


def parallel(songs):
    bad = tot = 0
    for s in songs:
        prev, at = [None] * 3, collections.defaultdict(dict)
        for k, v in enumerate(s["voices"]):
            for a, _, p in v: at[a][k] = p
        for t in sorted(at):
            c = at[t]; ks = sorted(c); hit = False
            for i in ks:
                for j in ks:
                    if i < j and None not in (prev[i], prev[j]) and prev[i] != c[i] and prev[j] != c[j]:
                        hit |= abs(prev[i] - prev[j]) % 12 == abs(c[i] - c[j]) % 12 and abs(c[i] - c[j]) % 12 in (0, 7)
            if len(ks) > 1: tot += 1; bad += hit
            for k in ks: prev[k] = c[k]
    return 100 * bad / tot


def quiet(songs):
    """最初に入ってから、声部が休んでいる時間の割合。"""
    r = tot = 0
    for s in songs:
        end = max(n[0] + n[1] for v in s["voices"] for n in v)
        for v in s["voices"]:
            if v: tot += end - v[0][0]; r += end - v[0][0] - sum(n[1] for n in v)
    return 100 * r / tot


def echo(songs):
    """モデルが自由に書いた部分の4音の動機のうち、その曲の主題に由来する割合。かっこは別の曲の主題との一致(偶然)。"""
    own = oth = tot = 0
    S = [{m for _, m in motifs(dict(s, voices=[[], s["subject"], []]), 1, 4)} for s in songs]
    for k, s in enumerate(songs):
        for v in range(3):
            fixed = {(e["t"] + a, p) for e in s["entries"] if e["v"] == v for a, d, p in e["notes"]}
            free = [n for n in s["voices"][v] if (n[0], n[2]) not in fixed]
            for _, m in motifs(dict(s, voices=[[], free, []]), 1, 4):
                tot += 1; own += m in S[k]; oth += m in S[(k + 1) % len(S)]
    return f"{100 * own / tot:.0f}% (偶然 {100 * oth / tot:.0f}%)"


def row(name, songs):
    print(f"{name} {len(songs)}曲: 拍頭の不協和{dissonance(songs):.0f}%  連続1・5・8度{parallel(songs):.1f}%  休み{quiet(songs):.0f}%  {talk(songs, 6)}")


songs = json.load(open(ROOT + "/data/trio.json")); train, val, bach = split(songs)
fug = [s for s in songs if s["work"].startswith("bachfugue")]
row("バッハの3声フーガ", fug); row("BWV 1043", bach); row("コレッリほか(検証)", val)
bank = {m for s in songs for v in range(3) for _, m in motifs(s, v, 10)}
for name, pat in (("前のフーガ", "fugue_??.json"), ("和音計画", "chord_??_*.json"), ("疾走", "run_??_*.json")):
    g = [json.load(open(f)) for f in sorted(glob.glob(ROOT + "/out/" + pat))]
    if len(g) < 2: continue
    row(name, g)
    h = [copied(s, bank, 10) for s in g]
    print("    自由に書いた部分での主題の動機", echo(g), f" 学習曲と10音一致 {100 * sum(a for a, _ in h) / sum(b for _, b in h):.1f}%",
          " 音数", [[len(v) for v in s["voices"]] for s in g])
