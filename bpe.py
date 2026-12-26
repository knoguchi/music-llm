"""1拍の中の音 (音高, フラグ) を低い順に並べ、頻出する隣どうしをBPEでまとめる。"""
import collections

SPECIAL = ["PAD", "EOS", "MAJOR", "MINOR", "BEAT0", "BEAT1", "BEAT2", "BEAT3"]


def merge(seq, a, b):
    out, i = [], 0
    while i < len(seq):
        if i + 1 < len(seq) and seq[i] == a and seq[i + 1] == b:
            out.append(a + b); i += 2
        else:
            out.append(seq[i]); i += 1
    return out


class BPE:
    def __init__(self, songs, n_merges, pitches=range(21, 109)):
        self.merges = []
        words = collections.Counter(tuple(tuple(n) for n in st) for s in songs for st in s["steps"])
        words = {w: ([(n,) for n in w], c) for w, c in words.items()}
        for _ in range(n_merges):
            pairs = collections.Counter()
            for seq, c in words.values():
                for p in zip(seq, seq[1:]):
                    pairs[p] += c
            if not pairs:
                break
            (a, b), c = min(pairs.items(), key=lambda x: (-x[1], x[0]))
            if c < 2:
                break
            self.merges.append((a, b))
            words = {w: (merge(q, a, b), c) for w, (q, c) in words.items()}
        self.vocab = SPECIAL + [((p, f),) for p in pitches for f in (0, 1)] + [a + b for a, b in self.merges]
        self.vocab = list(dict.fromkeys(self.vocab))
        self.id = {v: i for i, v in enumerate(self.vocab)}
        self.cache = {}

    def beat(self, step):
        w = tuple(tuple(n) for n in step)
        if w not in self.cache:
            q = [(n,) for n in w]
            for a, b in self.merges:
                if len(q) > 1:
                    q = merge(q, a, b)
            self.cache[w] = [self.id[x] for x in q]
        return self.cache[w]

    def encode(self, song):
        out = [self.id["MAJOR" if song["major"] else "MINOR"]]
        for b, st in zip(song["beats"], song["steps"]):
            out += [self.id[f"BEAT{b}"]] + self.beat(st)
        return out + [self.id["EOS"]]
