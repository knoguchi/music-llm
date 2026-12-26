"""緊張の材料(音の数、不協和、最高音、鳴る音の数)が、曲の中でどれだけ動くかを4小節ごとに測る。"""
import sys, glob
import numpy as np
from music_llm.models.form import Songs, TAGS, NAMES
from music_llm.data.corpus import decode
R = np.array([0, 1, .35, .1, .05, 0, .6, 0, .05, .1, .35, 1])       # 音程ごとの不協和

def curve(ids):
    n, L = decode(ids); B = max(x[0] for x in n) // L + 1; out = []
    for s in range(0, B - 3, 4):
        w = [x for x in n if x[0] < (s + 4) * L and x[1] > s * L]; at = [x for x in w if x[0] >= s * L]
        if not at: continue
        d = []; k = []
        for t in range(s * L, (s + 4) * L, 6):
            p = [x[2] for x in w if x[0] <= t < x[1]]; k.append(len(p))
            if len(p) > 1: d.append(np.mean([R[abs(a - b) % 12] for i, a in enumerate(p) for b in p[i + 1:]]))
        out.append((len(at) / (4 * L / 12), np.mean(d) if d else 0, max(x[2] for x in at), np.mean(k)))
    return np.array(out)

def move(c): return [c[:, 0].std() / c[:, 0].mean(), c[:, 1].std(), c[:, 2].std(), c[:, 3].std() / max(c[:, 3].mean(), .1), c[:, 1].mean()]
def show(name, L):
    C = [c for c in map(curve, L) if len(c) >= 6]; m = np.median([move(c) for c in C], 0)
    print(f"{name:16s}{len(C):4d}曲 音数の動き{m[0]:.2f} 不協和の動き{m[1]:.3f} 最高音の動き{m[2]:.1f}半音 厚みの動き{m[3]:.2f} 不協和の平均{m[4]:.3f}")

if __name__ == "__main__":
    d = Songs(); rng = np.random.default_rng(0); sz = (d.size > 800) & (d.size < 6000)
    T = lambda s: [d.song(i) for i in rng.permutation([i for i in np.nonzero(sz)[0] if s in [NAMES[k] for k in TAGS[i]]])[:120]]
    show("本物 星4以上", T("星:4以上")); show("本物 バッハ", T("作曲者:bach")); show("本物 ショパン", T("作曲者:chopin")); show("本物 賛美歌", T("曲種:賛美歌"))
    show("骨格から(form)", [np.load(f) for f in sorted(glob.glob("out/form_0?.npy"))]); show("前のモデル", [np.load(f) for f in sorted(glob.glob("out/mifa_0?.npy") + glob.glob("out/tango_0?.npy") + glob.glob("out/theme_0?.npy"))])
