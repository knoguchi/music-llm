"""調の定まり方を測る。使い方: python -m archive.trio.eval_tonal"""
import glob, json, random
import numpy as np
from archive.trio.harmony import ROOT, beats_of, label, CH

SC = {1: [0, 2, 4, 5, 7, 9, 11], 0: [0, 2, 3, 5, 7, 8, 10, 11]}
# Krumhansl-Kessler の調の輪郭
KK = {1: [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], 0: [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]}
PROF = np.array([np.roll(KK[m], k) for m in (1, 0) for k in range(12)], float)
PROF = (PROF - PROF.mean(1, keepdims=True)) / PROF.std(1, keepdims=True)
IN = np.array([[(p - k) % 12 in SC[m] for p in range(12)] for m in (1, 0) for k in range(12)], float)


def tonal(voices):
    end = max(n[0] + n[1] for v in voices for n in v)
    pc = beats_of(voices, end - end % 24)
    keys, clear, out = [], [], []
    for a in range(0, len(pc) - 7, 4):                 # 2小節の窓を1小節ずつずらす
        w = pc[a:a + 8].sum(0)
        if w.sum() == 0: continue
        z = (w - w.mean()) / (w.std() + 1e-9)
        c = PROF @ z / 12; k = int(c.argmax())
        keys.append(k); clear.append(c[k]); out.append(1 - w @ IN[k] / w.sum())
    # 平行調どうしは同じ調号とみなす
    sig = [(k if k < 12 else (k - 12 + 3)) % 12 for k in keys]
    dist = lambda a, b: min((7 * (a - b)) % 12, (7 * (b - a)) % 12)
    jump = np.mean([dist(a, b) for a, b in zip(sig, sig[1:])])
    lab = [label(x) if (x > 0).sum() >= 2 else None for x in pc]
    bass = [None] * len(pc)
    for a, d, p in voices[0]:
        for t in range(-(-a // 24), min(len(pc), -(-(a + d) // 24))): bass[t] = p % 12
    # 着地 = 属和音(長・属7)から5度下の三和音へ、低音も根音で着く
    cad = sum(x is not None and y is not None and CH[x][1] in ("長", "属7") and CH[y][1] in ("長", "短") and (CH[y][0] - CH[x][0]) % 12 == 5
              and bass[t + 1] == CH[y][0] for t, (x, y) in enumerate(zip(lab, lab[1:])))
    third = np.mean([CH[c][1] in ("長", "属7", "長7") for c in lab if c is not None])
    root = np.mean([bass[t] == CH[c][0] for t, c in enumerate(lab) if c is not None and bass[t] is not None])
    return np.mean(clear), 100 * np.mean(out), jump, 8 * cad / len(pc) * 4, 100 * third, 100 * root


def show(name, songs):
    r = np.array([tonal(s["voices"]) for s in songs]).mean(0)
    print(f"{name} {len(songs)}曲: 調の明瞭さ{r[0]:.2f} 調の外の音{r[1]:.0f}% 調の移り幅{r[2]:.2f}(5度圏/小節) V→I着地{r[3]:.1f}回/8小節 長和音{r[4]:.0f}% 低音が根音{r[5]:.0f}%", flush=True)


if __name__ == "__main__":
    S = [s for s in json.load(open(ROOT + "/data/trio.json")) if s["meter"] == "4/4"]
    fug = [s for s in S if s["work"].startswith("bachfugue")]
    show("バッハの3声フーガ 長調", [s for s in fug if s["major"]]); show("バッハの3声フーガ 短調", [s for s in fug if not s["major"]])
    show("BWV 1043 第1楽章", [s for s in S if s["work"] == "bwv1043"]); show("コレッリ", [s for s in S if s["work"].startswith("corelli")])
    for name, pat in (("前のフーガ", "fugue_??.json"), ("和音計画 短調", "chord_??_minor.json"), ("和音計画 長調", "chord_??_major.json"), ("疾走 短調", "run_??_minor.json"), ("疾走 長調", "run_??_major.json")):
        g = [json.load(open(f)) for f in sorted(glob.glob(ROOT + "/out/" + pat))]
        if g: show(name, g)
