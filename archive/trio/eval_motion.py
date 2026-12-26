"""疾走感・進行感を測る。使い方: python -m archive.trio.eval_motion"""
import collections, glob, json
import numpy as np
from archive.trio.harmony import ROOT, beats_of, label, CH

DEG = [0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6]


def motion(s):
    V = s["voices"]; end = max(n[0] + n[1] for v in V for n in v)
    on = {a for v in V for a, _, _ in v}
    slot = lambda g: np.array([t in on for t in range(0, end - 96, g)])
    e8, e16 = slot(12), slot(6)
    # 1/16が途切れず続く長さ(拍)の最大
    run = best = 0
    for x in e16:
        run = run + 1 if x else 0; best = max(best, run)
    beats = [e16[i:i + 4].all() for i in range(0, len(e16) - 3, 4)]
    bass = V[0]
    b8 = np.mean([d <= 12 for _, d, _ in bass]) if bass else 0
    # ゼクエンツ: 同じ声部の動機(半小節か1小節)が、次の同じ長さでそのまま段をずらして現れる割合
    seq = tot = 0
    k = s["key"]
    for v in V[1:]:
        at = collections.defaultdict(list)
        for a, d, p in v: at[a // 48].append((a % 48, d, 7 * ((p - k) // 12) + DEG[(p - k) % 12]))
        for h in at:
            for w in (1, 2):
                x = [(a + 48 * i, d, q) for i in range(w) for a, d, q in at.get(h + i, [])]
                y = [(a + 48 * i, d, q) for i in range(w) for a, d, q in at.get(h + w + i, [])]
                if len(x) >= 4 * w:
                    tot += 1; seq += len(x) == len(y) and all(a[:2] == b[:2] for a, b in zip(x, y)) and len({b[2] - a[2] for a, b in zip(x, y)}) <= 2 and x[0][2] != y[0][2]
    lab = [label(x) if (x > 0).sum() >= 2 else None for x in beats_of(V, end - end % 24)]
    # 根音が5度下がる進行の割合(和音が変わった所だけ)
    ch = [(CH[a][0], CH[b][0]) for a, b in zip(lab, lab[1:]) if a is not None and b is not None and CH[a][0] != CH[b][0]]
    fifth = np.mean([(b - a) % 12 == 5 for a, b in ch]) if ch else 0
    return 100 * e8.mean(), 100 * e16.mean(), 100 * np.mean(beats), best / 4, sum(map(len, V)) / (end / 24), 100 * b8, 100 * seq / max(tot, 1), 100 * fifth


def show(name, songs):
    r = np.array([motion(s) for s in songs]).mean(0)
    print(f"{name} {len(songs)}曲: 1/8が埋まる{r[0]:.0f}% 1/16が埋まる{r[1]:.0f}% 1/16で埋まる拍{r[2]:.0f}% 最長の無窮動{r[3]:.0f}拍 1拍{r[4]:.1f}音 低音の1/8以下{r[5]:.0f}% ゼクエンツ{r[6]:.0f}% 5度下行{r[7]:.0f}%", flush=True)


if __name__ == "__main__":
    S = [s for s in json.load(open(ROOT + "/data/trio.json")) if s["meter"] == "4/4"]
    show("バッハの3声フーガ", [s for s in S if s["work"].startswith("bachfugue")]); show("BWV 1043 第1楽章", [s for s in S if s["work"] == "bwv1043"])
    show("シンフォニア", [s for s in S if s["work"].startswith("bachsinfonia")])
    for name, pat in (("前回の10曲", "chord_??_*.json"), ("疾走", "run_??_*.json")):
        g = [json.load(open(f)) for f in sorted(glob.glob(ROOT + "/out/" + pat))]
        if g: show(name, g)
