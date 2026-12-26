"""4/4のコラールを、ハ長調/イ短調に移調して1拍=1タプルに変換する。

タプル = 拍の頭で鳴っている音の (MIDI番号, アタックなら1/サスティーンなら0) を低い順に並べたもの。
"""
import collections, glob, json, os, re, sys
from fractions import Fraction as F

PC = dict(c=0, d=2, e=4, f=5, g=7, a=9, b=11)


def pitch(tok):
    m = re.search(r"([A-Ga-g])\1*", tok)
    s = m.group(0)
    octave = 3 + len(s) if s[0].islower() else 4 - len(s)
    return 12 * (octave + 1) + PC[s[0].lower()] + tok.count("#") - tok.count("-")


def dur(tok):
    m = re.search(r"(\d+)(\.*)", tok)
    n = int(m.group(1))
    base = F(8) if n == 0 else F(4, n)
    return base * (2 - F(1, 2 ** len(m.group(2))))


def parse(path):
    """(notes, 調, 小節線の時刻, 終わりの時刻)。notes = [(開始, 終了, 音高, 声部)]、タイは1音につなぐ。"""
    notes, bars, key = [], [], None
    sections, order, ferm = [], None, set()     # [(名前, 開始)]、演奏順、フェルマータの時刻
    free, open_tie = [F(0)] * 4, [None] * 4
    t = F(0)
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line or line[0] == "!":
            continue
        if line[0] == "*":
            if m := re.search(r"\*([A-Ga-g])([#-]?):([a-z]*)", line):
                key = m.groups()
            first = line.split("\t")[0]
            if m := re.fullmatch(r"\*>\[(.*)\]", first):
                order = m.group(1).split(",")
            elif m := re.fullmatch(r"\*>(\w+)", first):
                sections.append((m.group(1), max(free)))
            continue
        if line[0] == "=":
            t = max(free)
            if len(set(free)) != 1:
                raise ValueError(f"声部の長さが小節線で不一致 {path}: {line}")
            if re.match(r"=\d", line):
                bars.append(t)
            continue
        toks = line.split("\t")
        t = min(free)
        for v, tok in enumerate(toks):
            if tok == ".":
                continue
            if free[v] != t:
                raise ValueError(f"声部のずれ {path}: {line}")
            end = t + dur(tok)
            free[v] = end
            if ";" in tok:
                ferm.add(t)
            if "r" in tok:
                continue
            p = pitch(tok)
            if ("]" in tok or "_" in tok) and open_tie[v] is not None:
                i = open_tie[v]
                notes[i] = (notes[i][0], end, p, v)
            else:
                notes.append((t, end, p, v))
                open_tie[v] = len(notes) - 1
            if "]" in tok:
                open_tie[v] = None
    return notes, key, bars, max(free), sections, order, ferm


def shift(key):
    """長調系はC、短調系はAへ。動かす幅は -6..+5 半音。"""
    letter, acc, mode = key
    major = letter.isupper() and mode in ("", "mix")
    tonic = PC[letter.lower()] + (acc == "#") - (acc == "-")
    return ((0 if major else 9) - tonic + 6) % 12 - 6, major


def convert(path):
    notes, key, bars, end, sections, order, ferm = parse(path)
    s, major = shift(key)
    off = bars[0] % 4
    if any((b - off) % 4 for b in bars):
        raise ValueError(f"小節線が4拍ごとでない {path}: {[str(b) for b in bars]}")
    # 弱起が半端な長さでも、小節線に合わせた拍の頭で拾う
    t, beats, steps, voices, times = off % 1, [], [], [], []
    while t < end:
        d, vs = {}, [None] * 4      # vs = バス、テノール、アルト、ソプラノ。None は休符
        for a, b, p, v in notes:
            if a <= t < b:
                d[p + s] = max(d.get(p + s, 0), int(a == t))
                vs[v] = [p + s, int(a == t)]
        voices.append(vs)
        steps.append(sorted(d.items()))
        beats.append(int((t - off) % 4)); times.append(t)
        t += 1
    fermata = [int(any(t <= f < t + 1 for f in ferm)) for t in times]
    # 反復を開いた演奏順。play = 拍の番号の列、form = 各拍の部分名
    play, form = list(range(len(times))), [""] * len(times)
    if order and sections:
        ends = [b for _, b in sections[1:]] + [end]
        span = {n: (a, b) for (n, a), b in zip(sections, ends)}
        play, form = [], []
        for n in order:
            i = [k for k, t in enumerate(times) if span[n][0] <= t < span[n][1]]
            play += i; form += [n] * len(i)
    return dict(fermata=fermata, play=play, form=form, order=order, name=os.path.basename(path)[:-4], major=major, shift=s, beats=beats, steps=steps, voices=voices)


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    songs, skipped = [], []
    for f in sorted(glob.glob(root + "/data/bach/bach-370-chorales/kern/*.krn")):
        if set(re.findall(r"\*M(\d+/\d+)", open(f, encoding="utf-8").read())) != {"4/4"}:
            continue
        try:
            songs.append(convert(f))
        except ValueError as e:
            skipped.append(str(e))
    json.dump(songs, open(root + "/data/chorales_beats.json", "w"))
    print("曲", len(songs), "拍", sum(len(s["steps"]) for s in songs), "長調", sum(s["major"] for s in songs))
    print("除外", len(skipped), *skipped, sep="\n  ")
