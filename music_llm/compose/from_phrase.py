"""フレーズを渡して曲を書かせる。フレーズは手本の曲から抜くか、音名で書く。

使い方: python -m music_llm.compose.from_phrase 出力名 温度 フレーズ...
  val:番号:小節:小節数[:m]   検証曲から抜く (m = 旋律だけ)
  pdmx:ID:小節:小節数[:m]    PDMXの曲から抜く
  "拍子 E4:1 G4:.5 - :.5 | ..."   音名:拍数。- は休み、| は小節線
"""
import sys, tarfile
import numpy as np, torch
from music_llm.data.corpus import ROOT, G, NOTE0, POS0, encode, note
from music_llm.models.gpt import Data
from music_llm.models.phrase import PHRASE, SEP, MID, END, melody, text
from music_llm.compose.sample import load, write, midi, render


def around(net, phrases, new, temp):
    """フレーズの小節から後ろ、そのあと前を書かせて、曲の順に並べ直す。返り値は (曲, フレーズの小節の番号)。"""
    r = []
    for o in write(net, [[PHRASE, *p, SEP] for p in phrases], new, temp, stop=END):
        o = o[o.index(SEP) + 1:]; j = o.index(MID) if MID in o else len(o)
        front = [x for x in o[j + 1:] if x != END]; r.append((front + o[:j], front.count(3) + 1))
    return r


def spelled(s):
    N = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11); out, t, on = [3], 0, False
    for w in s.split()[1:]:
        if w == "|": out.append(3); t = 0; continue
        p, d = w.split(":")
        if p != "-":
            k = N[p[0]] + p.count("#") - p[1:].count("b") + 12 * (int(p[-1]) + 1)
            out += [POS0 + round(t), note(k, 1)]; on = True
        elif on: out.append(POS0 + round(t)); on = False
        t += float(d) * G
    return out


def bars(ids, a, n, mel):
    b = np.r_[np.nonzero(ids == 3)[0], len(ids) - 1]
    x = [int(k) for k in ids[b[a]:b[a + n]]]
    return melody(x) if mel else x


def runs(ids):
    """打鍵の列(いちばん上の音)を、直前との音程差で。"""
    p = [(x - NOTE0) // 2 for x in melody(ids) if NOTE0 <= x < NOTE0 + 176]
    return p, tuple(np.diff(p).tolist())


def attacks(ids, L=None):
    """[(時刻, 音高)] 小節の長さは曲の最頻値。"""
    from music_llm.data.corpus import decode
    return [(a, p) for a, _, p in decode(ids, [L] * 99 if L else ())[0]]


def returns(ph, song, L):
    """フレーズの打鍵(時刻差, 音程差)が、曲のどこに何割そろうか。移調しても、1/12拍ずらさず数える。"""
    q = attacks(ph, L); song = attacks(song)
    top = {}
    for t, p in q: top[t] = max(p, top.get(t, 0))                # フレーズのいちばん上の線
    q = sorted(top.items()); have = set(song); hits = {}
    t0, p0 = q[0]
    for t, p in song:
        hits[(t, p - p0)] = sum((t + a - t0, b + p - p0) in have for a, b in q) / len(q)
    return hits


if __name__ == "__main__":
    name, temp, ph, size = sys.argv[1], float(sys.argv[2]), [], {}
    d = Data(ROOT + "/data/pdmx/tokens.npz") if any(a.startswith("val:") for a in sys.argv) else None      # 検証曲から抜くときだけ読む
    for a in sys.argv[3:]:
        f = a.split(":")
        if f[0] == "val": ph.append(bars(d.song(int(f[1])), int(f[2]), int(f[3]), "m" in f[4:]))
        elif f[0] == "pdmx":
            from symusic import Score
            with tarfile.open(ROOT + "/data/pdmx/mid.tar.gz", "r|gz") as t:
                s = next(Score.from_midi(t.extractfile(m).read()) for m in t if f[1] in m.name)
            ns = [(x.start, x.end, x.pitch) for tr in s.tracks for x in tr.notes]
            e, _ = encode(ns, [(x.time, 4 * G * x.numerator // x.denominator) for x in s.time_signatures], s.ticks_per_quarter)
            ph.append(bars(np.array(e), int(f[2]), int(f[3]), "m" in f[4:])); size[len(ph) - 1] = max(set(q := [4 * G * x.numerator // x.denominator for x in s.time_signatures]), key=q.count)
        else: ph.append(spelled(a))
    m, _ = load("gpt_around"); torch.manual_seed(0)
    for i, p in enumerate(ph):
        song, at = around(m, [p], 2046 - len(p), temp)[0]
        base = f"{ROOT}/out/{name}_{i:02d}"; midi(song, base + ".mid"); render(base); P = size.get(i, 48); midi(p, f"{base}_phrase.mid", lens=[P] * 99); np.save(base + ".npy", np.array(song)); render(base + "_phrase")
        H = returns(p, song, P); r = sorted(((v, k) for k, v in H.items() if v >= .75), reverse=True)
        from music_llm.data.corpus import decode
        L = decode(song)[1]; seen = sorted({(k[0] // L + 1, k[1]) for _, k in r})
        print(i, text(p)[:150], "\n  ", song.count(3), "小節", f"フレーズは{at}小節目", "終止まで" if 2 in song else "途中", "最もそろった所 %.0f%%" % (100 * max(H.values())), "75%以上そろう (小節, 移調)", seen[:14], flush=True)
