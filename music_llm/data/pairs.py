"""When in Romeの楽譜(score.mxl)と分析(analysis.txt)を、小節番号と拍で対応づける。"""
import glob, os, pickle, re, sys, warnings, zipfile
from multiprocessing import Pool
import numpy as np
from music_llm.data.corpus import ROOT
from music_llm.models.roman import DIR, read
warnings.filterwarnings("ignore")


def unit(meter, at):
    """分析の1拍が4分音符いくつ分か。"""
    n, d = (int(x) for x in re.search(r"(\d+)/(\d+)", meter).groups()); q = 4 / d
    if n in (6, 9, 12): return 3 * q
    if n == 3 and d >= 8 and not any(b >= 2 for e in at.values() for b, _, _ in e): return 3 * q
    return q


def score(path):
    """楽譜を読む。埋め込まれた和声記号は、読み込みが止まるので先に外す。"""
    from music21 import converter
    if path.endswith(".krn"): return converter.parse(path)
    z = zipfile.ZipFile(path); n = next(x for x in z.namelist() if x.endswith((".xml", ".musicxml")) and not x.startswith("META"))
    x = re.sub(r"<harmony\b.*?</harmony>", "", z.read(n).decode("utf-8", "ignore"), flags=re.S)
    return converter.parseData(x, format="musicxml")


def one(job):
    f, an, sc = job
    try:
        bars, meter, home, bad, n, at = read(an, True)
        if not at or home is None: return f, "分析なし"
        s = score(sc); M = {}
        for p in s.parts:
            for m in p.getElementsByClass("Measure"):
                if m.numberSuffix: continue
                r = M.setdefault(m.number, [0.0, []]); r[0] = max(r[0], float(m.duration.quarterLength))
                for e in m.recurse().notes:
                    if e.duration.isGrace or not hasattr(e, "pitches"): continue
                    o = float(e.getOffsetInHierarchy(m)); r[1] += [(o, float(e.quarterLength), x.midi) for x in e.pitches]
        u = unit(meter, at); k = sorted(set(M) & set(at))
        if len(k) < 8: return f, "小節が合わない"
        return f, (home, [(M[i][0], M[i][1], [((b - 1) * u, key, c) for b, key, c in at[i]]) for i in k], len(M), len(at))
    except Exception as e: return f, "読めない " + type(e).__name__


if __name__ == "__main__":
    J = []
    for sc in glob.glob(DIR + "/**/score.mxl", recursive=True):
        f = os.path.dirname(sc); an = next((f + x for x in ("/analysis.txt", "/analysis.rntxt") if os.path.exists(f + x)), None)
        if an: J.append((f, an, sc))
    for f in glob.glob(DIR + "/Early_Choral/Bach,_Johann_Sebastian/Chorales/*"):
        k = f"{ROOT}/data/bach/bach-370-chorales/kern/chor{os.path.basename(f)}.krn"
        if os.path.exists(k): J.append((f, f + "/analysis.txt", k))
    J.sort(key=lambda j: -os.path.getsize(j[2])); F = J; R, W = {}, {}
    with Pool(12) as p:
        for i, (f, r) in enumerate(p.imap_unordered(one, F)):
            if isinstance(r, str): W[r] = W.get(r, 0) + 1
            else: R[f[len(DIR) + 1:]] = r
    pickle.dump(R, open(ROOT + "/data/harmony/pairs.pkl", "wb")); print("組", len(F), "使える", len(R), W, "小節", sum(len(r[1]) for r in R.values()))
