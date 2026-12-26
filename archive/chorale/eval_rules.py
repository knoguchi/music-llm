"""music21のVoiceLeadingQuartetで禁則を数え、バッハ・生成曲・拍を混ぜたバッハを比べる。"""
import collections, json, random
from functools import lru_cache
from music21 import note, voiceLeading

RULES = dict(連続5度="parallelFifth", 連続8度="parallelOctave", 連続1度="parallelUnison",
             隠伏5度="hiddenFifth", 隠伏8度="hiddenOctave", 声部の追い越し="voiceOverlap")


@lru_cache(None)
def N(p):
    return note.Note(p)


@lru_cache(None)
def check(lo1, lo2, hi1, hi2):
    q = voiceLeading.VoiceLeadingQuartet(N(hi1), N(hi2), N(lo1), N(lo2))
    return tuple(bool(getattr(q, m)()) for m in RULES.values())


def count(songs):
    c, n = collections.Counter(), 0
    for s in songs:
        for a, b in zip(s["steps"], s["steps"][1:]):
            a, b = [p for p, _ in a], [p for p, _ in b]
            if len(a) != 4 or len(b) != 4 or a == b:
                continue
            n += 1
            hit = set()
            for i in range(4):
                for j in range(i + 1, 4):
                    # 隠伏は外声だけを見る
                    for name, x in zip(RULES, check(a[i], b[i], a[j], b[j])):
                        if x and (not name.startswith("隠伏") or (i, j) == (0, 3)):
                            hit.add(name)
            c.update(hit)
    return n, {k: 100 * c[k] / n for k in RULES}


if __name__ == "__main__":
    import torch
    from archive.chorale.generate import generate
    from archive.chorale.train import GPT, ROOT, DEV
    torch.manual_seed(1)
    ck = torch.load(ROOT + "/model.pt", weights_only=True)
    m = GPT(len(ck["vocab"])).to(DEV); m.load_state_dict(ck["state"]); m.eval()
    gen = sum([generate(m, ck["vocab"], 48, k, 0.9) for k in (True, False)], [])
    real = [s for s in json.load(open(ROOT + "/data/chorales_beats.json")) if s["name"] in set(ck["val"])]
    rng = random.Random(0)
    shuf = [dict(s, steps=rng.sample(s["steps"], len(s["steps"]))) for s in real]
    for name, x in (("バッハ", real), ("生成", gen), ("混ぜたバッハ", shuf)):
        n, r = count(x)
        print(name, n, " ".join(f"{k}{v:.1f}%" for k, v in r.items()), flush=True)
