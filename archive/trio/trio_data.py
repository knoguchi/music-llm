"""2本のヴァイオリンと低音の曲を、声部 0=低音 1=第2Vn 2=第1Vn の (開始, 長さ, 音高) に変換する。

時間の単位は1拍(4分音符)の1/24。装飾音符は省き、重音はVnなら上、低音なら下の音だけを使う。
"""
import collections, glob, json, os, re
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
U = 24
WANT = dict(bachfugue=(3,), bachsinfonia=(3,), concerto=(7,), vivaldi6=(5,))
SOLO = (2, 1, 0)          # 独奏チェロ、独奏Vn2、独奏Vn1


def voice(part, top):
    d = {}
    for n in part.flatten().notes:
        if n.duration.isGrace or n.quarterLength == 0:
            continue
        a = round(float(n.offset) * U); p = [q.midi for q in n.pitches]
        e = (max(p) if top else min(p), max(1, round(float(n.quarterLength) * U)))
        if a not in d or (e[0] > d[a][0]) == top:
            d[a] = e
    ks = sorted(d)
    return [[a, min(d[a][1], (b - a) if b is not None else 10**9), d[a][0]] for a, b in zip(ks, ks[1:] + [None])]


def one(job):
    from music21 import converter, stream
    path, work = job
    name = os.path.basename(path)[:-4]
    try:
        s = converter.parse(path)
        if path.endswith(".mid"):
            s = s.quantize((4, 3), recurse=True) or s
            parts = list(s.parts); pick = [parts[5], parts[1], parts[0]]
            key, major = (5, True) if name.endswith("-1") else (2, False)     # 第2楽章だけヘ長調
            ts = next(iter(s.recurse().getElementsByClass("TimeSignature")))
            L = round(ts.barDuration.quarterLength * U)
            end = max(round(float(p.highestTime) * U) for p in pick)
            bars, meter = list(range(0, end, L)), ts.ratioString
            pick = [p.stripTies() for p in pick]
        else:
            text = open(path, encoding="utf-8", errors="replace").read()
            head = next(l for l in text.splitlines() if l.startswith("**")).split("\t")
            nk = sum(h == "**kern" for h in head)
            parts = list(s.parts)
            if len(parts) != nk or nk not in WANT.get(work.split("-")[0], (nk,)) or nk < 3:
                return name, f"パート数 {len(parts)} / {nk}"
            if nk == 7:                      # 合奏協奏曲は独奏群(後の表)を使う
                pick = [parts[i] for i in SOLO]
            else:
                pick = [parts[-1], parts[1], parts[0]]     # music21は高いパートから並べる
            # 曲頭のラベルだけを使う。途中のラベルは転調先なので曲全体の調ではない
            rows = text.splitlines()
            head_end = next(i for i, l in enumerate(rows) if l and l[0] not in "!*=")
            m = re.search(r"\*([A-Ga-g])([#-]?):", "\n".join(rows[:head_end]))
            if m:
                key = (dict(c=0, d=2, e=4, f=5, g=7, a=9, b=11)[m[1].lower()] + (m[2] == "#") - (m[2] == "-")) % 12
                major = m[1].isupper()
            else:                       # 調の記載がない曲は音から推定する
                k = s.analyze("key")
                low = [n for n in parts[-1].flatten().notes][-1].pitches[0].pitchClass
                k = next((c for c in [k] + k.alternateInterpretations[:3] if c.tonic.pitchClass == low), k)
                key, major = k.tonic.pitchClass, k.mode == "major"
            meter = re.search(r"\*M(\d+/\d+)", text)[1]
            bars = sorted({round(float(x.offset) * U) for x in parts[0].getElementsByClass(stream.Measure)})
            pick = [p.stripTies() for p in pick]
        v = [voice(p, i > 0) for i, p in enumerate(pick)]
        if not all(v):
            return name, "空の声部"
        if bars[0] != 0:
            bars = [0] + bars
        return name, dict(name=name, work=work, key=key, major=major, meter=meter, bars=bars, voices=v)
    except Exception as e:
        return name, f"{type(e).__name__}: {e}"


if __name__ == "__main__":
    D = ROOT + "/data/duo/"
    jobs = [(f, "corelli-" + os.path.basename(f)[:7]) for f in sorted(glob.glob(D + "corelli-trio-sonatas/kern/*.krn"))]
    for f in sorted(glob.glob(D + "vivaldi/op01/kern/*.krn")):
        jobs.append((f, "vivaldi-" + re.sub(r"[a-z]?(-?\d*)?\.krn$", "", os.path.basename(f))))
    B = ROOT + "/data/bach/"
    for f in sorted(glob.glob(B + "bach-wtc-fugues/kern/*.krn") + glob.glob(B + "art-of-the-fugue/**/*.krn", recursive=True)
                    + glob.glob(B + "bach-musical-offering/**/*.krn", recursive=True)):
        jobs.append((f, "bachfugue-" + os.path.basename(f)[:-4]))
    jobs += [(f, "bachsinfonia-" + os.path.basename(f)[:-4]) for f in sorted(glob.glob(B + "inventions/kern/sinfo*.krn"))]
    jobs += [(f, "concerto-" + os.path.basename(f).split("-")[0]) for f in sorted(glob.glob(D + "humdrum-corelli/op6/*.krn"))]
    jobs += [(f, "vivaldi6-" + os.path.basename(f)[:-6]) for f in sorted(glob.glob(D + "vivaldi-op6/kern/*.krn"))]
    jobs += [(f"{ROOT}/data/bach/bwv1043/mid/score{x}.mid", "bwv1043") for x in ("", "-1", "-2")]
    with Pool(6) as p:
        res = p.map(one, jobs, chunksize=2)
    ok = [r for _, r in res if isinstance(r, dict)]
    json.dump(ok, open(ROOT + "/data/trio.json", "w"))
    print("変換", len(ok), "失敗", [r for r in res if not isinstance(r[1], dict)])
    print("音", sum(len(v) for s in ok for v in s["voices"]), "作品", len({s["work"] for s in ok}))
    print(collections.Counter(s["meter"] for s in ok))
