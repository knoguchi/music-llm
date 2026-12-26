"""変換結果を、別実装(music21)で読んだ楽譜と全拍で照合し、語彙を数える。"""
import collections, json, os, random
from music21 import converter
root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
songs = json.load(open(root + "/data/chorales_beats.json"))
ok = bad = 0; badsongs = []
for s in songs:
    sc = converter.parse(f"{root}/data/bach/bach-370-chorales/kern/{s['name']}.krn").stripTies()
    ns = []
    for p in sc.parts:
        for n in p.flatten().notes:
            for q in n.pitches:
                ns.append((float(n.offset), float(n.offset + n.quarterLength), q.midi + s["shift"]))
    b0 = None
    # 開始位置は変換側と同じ端数を使う: 端数0と0.5の両方を試し、良い方を採る
    best = None
    for frac in (0.0, 0.5):
        g = 0
        for i, st in enumerate(s["steps"]):
            t = i + frac; d = {}
            for a, b, m in ns:
                if a <= t + 1e-6 and t + 1e-6 < b: d[m] = max(d.get(m, 0), int(abs(a - t) < 1e-3))
            g += sorted(d.items()) == [tuple(x) for x in st]
        best = max(best or 0, g)
    ok += best; bad += len(s["steps"]) - best
    if best != len(s["steps"]): badsongs.append((s["name"], len(s["steps"]) - best))
print("一致", ok, "不一致", bad, badsongs[:20])
T = lambda s: [tuple(map(tuple, x)) for x in s["steps"]]
P = lambda s: [tuple(p for p, _ in x) for x in s["steps"]]
C = lambda s: [tuple(sorted({p % 12 for p, _ in x})) for x in s["steps"]]
random.seed(0); idx = list(range(len(songs))); random.shuffle(idx); val = set(idx[:33])
for name, f in (("音+フラグ", T), ("音のみ", P), ("12音の有無", C)):
    c = collections.Counter(x for s in songs for x in f(s))
    tr = {x for i, s in enumerate(songs) if i not in val for x in f(s)}
    v = [x for i in val for x in f(songs[i])]
    print(name, "種類", len(c), "1回だけ", sum(n == 1 for n in c.values()), "検証曲の未知率 %.1f%%" % (100 * sum(x not in tr for x in v) / len(v)))
el = collections.Counter(tuple(n) for s in songs for x in s["steps"] for n in x)
print("要素の種類", len(el), "総数", sum(el.values()))
