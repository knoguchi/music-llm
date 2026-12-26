"""コラールから和音の進み方を学び、主題に合う進行を計画する。進行の安定度も測る。使い方: python -m archive.trio.harmony"""
import json, math, os
from functools import lru_cache
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TYPES = dict(長=(0, 4, 7), 短=(0, 3, 7), 減=(0, 3, 6), 属7=(0, 4, 7, 10), 短7=(0, 3, 7, 10), 長7=(0, 4, 7, 11), 半減7=(0, 3, 6, 10), 減7=(0, 3, 6, 9))
NAMES = list(TYPES)
CH = [(r, n) for r in range(12) for n in NAMES]                    # 状態 = (根音, 種類)
TONES = np.array([[(p - r) % 12 in TYPES[n] for p in range(12)] for r, n in CH], float)
SIZE = TONES.sum(1)
SHIFT = [np.array([((r - k) % 12) * len(NAMES) + NAMES.index(n) for r, n in CH]) for k in range(12)]    # 絶対→調kから見た番号


def fit_score(pc):
    """12音の重みに対する各和音の当てはまり。和音外の音を減点し、四和音より三和音をわずかに優先する。"""
    miss = pc @ (1 - TONES).T
    hit = (np.minimum(pc[None] > 0, TONES > 0)).sum(1) / SIZE
    return -4.0 * miss / max(pc.sum(), 1e-9) + 1.0 * hit - 0.15 * (SIZE == 4)


def label(pc):
    return int(np.argmax(fit_score(pc)))


@lru_cache(None)
def learn():
    """長調・短調ごとの P(次の和音 | 今の和音, 次が何拍目か)。調の主音から見た番号で数える。"""
    T = np.zeros((2, 4, 96, 96)); S = np.zeros((2, 96))
    for s in json.load(open(ROOT + "/data/chorales_beats.json")):
        tonic, m = (0, 1) if s["major"] else (9, 0)
        seq = []
        for st in s["steps"]:
            pc = np.zeros(12)
            for p, _ in st: pc[p % 12] += 1
            seq.append(SHIFT[tonic][label(pc)] if pc.sum() >= 3 else None)
        for a, b, beat in zip(seq, seq[1:], s["beats"][1:]):
            if a is not None and b is not None:
                T[m, beat, a, b] += 1; S[m, b] += 1
    out = np.zeros_like(T)
    for m in range(2):
        uni = (S[m] + 0.02) / (S[m] + 0.02).sum()
        big = T[m].sum(0); big = (big + 3 * uni) / (big.sum(1, keepdims=True) + 3)
        for b in range(4):
            out[m, b] = (T[m, b] + 4 * big) / (T[m, b].sum(1, keepdims=True) + 4)
    return np.log(out), [np.log((S[m] + 0.02) / (S[m] + 0.02).sum()) for m in range(2)]


def step(key, major, beat):
    """絶対的な和音番号での遷移の対数確率。"""
    i = SHIFT[key]
    return learn()[0][int(major), beat][np.ix_(i, i)]


def beats_of(voices, end):
    """拍ごとの12音の重み(鳴っている長さ)。"""
    pc = np.zeros((end // 24, 12))
    for v in voices:
        for a, d, p in v:
            for t in range(a // 24, min(len(pc), -(-(a + d) // 24))):
                pc[t, p % 12] += min(a + d, 24 * t + 24) - max(a, 24 * t)
    return pc


def plan(pc, keys, fixed=None, temp=0.7, rng=None):
    """決まっている音 pc と各拍の調 keys=[(主音, 長調か)] に合う和音の列を、確率に従って1つ選ぶ。fixed={拍: 和音}"""
    rng = rng or np.random.default_rng(0)
    n = len(pc)
    emit = np.zeros((n, 96))
    for t in range(n):
        if pc[t].sum():
            emit[t] = 1.6 * fit_score(pc[t]) * min(1.5, 0.5 + pc[t].sum() / 24)
        if fixed and t in fixed:
            emit[t] = -1e6; emit[t, fixed[t]] = 0
    A = [step(k, m, t % 4) / temp for t, (k, m) in enumerate(keys)]
    f = np.zeros((n, 96)); f[0] = learn()[1][int(keys[0][1])][SHIFT[keys[0][0]]] + emit[0]
    for t in range(1, n):
        x = f[t - 1][:, None] + A[t]; c = x.max(0)
        f[t] = c + np.log(np.exp(x - c).sum(0)) + emit[t]
    draw = lambda w: int(rng.choice(96, p=np.exp(w - w.max()) / np.exp(w - w.max()).sum()))
    out = [draw(f[-1])]
    for t in range(n - 1, 0, -1):
        out.append(draw(f[t - 1] + A[t][:, out[-1]]))
    z = f[-1]
    return out[::-1], float(z.max() + math.log(np.exp(z - z.max()).sum()))


def stability(s):
    """進行の安定度: 和音の移り(1拍ごと)がコラールの進み方でどれだけ起こりやすいか。2小節ずつ一番合う調で測った平均 (nat/拍)。

    もう1つは、拍の音が1つの三和音・七の和音だけで説明できる重みの割合。最後は減和音の割合。
    """
    end = max(n[0] + n[1] for v in s["voices"] for n in v)
    pc = beats_of(s["voices"], end - end % 24)
    lab = [label(x) if (x > 0).sum() >= 2 else None for x in pc]
    inside = sum(float(x @ TONES[c]) for x, c in zip(pc, lab) if c is not None) / sum(x.sum() for x, c in zip(pc, lab) if c is not None)
    off = 0
    score = []
    for a in range(0, len(lab) - 8, 8):
        w = [(t, lab[t - 1], lab[t]) for t in range(a + 1, a + 9) if lab[t - 1] is not None and lab[t] is not None]
        if len(w) >= 4:
            score.append(max(np.mean([step(k, m, t % 4)[x, y] for t, x, y in w]) for k in range(12) for m in (0, 1)))
    dim = np.mean([CH[c][1] in ("減", "半減7", "減7") for c in lab if c is not None])
    return np.mean(score), inside, dim


def show(name, songs):
    r = np.array([stability(s) for s in songs])
    print(f"{name} {len(songs)}曲: 進行の安定度 {r[:, 0].mean():.2f} nat/拍  和音の中の音 {100 * r[:, 1].mean():.0f}%  減和音 {100 * r[:, 2].mean():.0f}%", flush=True)


if __name__ == "__main__":
    import glob, random
    songs = [s for s in json.load(open(ROOT + "/data/trio.json")) if s["meter"] == "4/4"]
    show("バッハの3声フーガ", [s for s in songs if s["work"].startswith("bachfugue")])
    show("BWV 1043 第1楽章", [s for s in songs if s["work"] == "bwv1043"])
    show("コレッリ", [s for s in songs if s["work"].startswith("corelli")][:40])
    g = [json.load(open(f)) for f in sorted(glob.glob(ROOT + "/out/fugue_??.json"))]
    show("今のフーガ", g)
    for m, key, name in ((1, 0, "ハ長調"), (0, 9, "イ短調")):
        c, _ = plan(np.zeros((16, 12)), [(key, m)] * 16, rng=np.random.default_rng(1))
        print("学んだ進行の例", name, " ".join("C C# D E- E F F# G A- A B- B".split()[CH[x][0]] + dict(長="", 短="m", 減="dim", 属7="7", 短7="m7", 長7="M7", 半減7="m7-5", 減7="dim7")[CH[x][1]] for x in c))
