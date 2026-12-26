"""声部つきの学習と評価。1拍 = [BEATn, バス, テノール, アルト, ソプラノ] の5トークン固定。

sep=True:  声部ごとに別のID (声部, 音高, フラグ)
sep=False: IDは共通で、声部は並び順だけで表す
使い方: python -m archive.chorale.voices
"""
import json, random
import torch
from archive.chorale.train import GPT, ROOT, DEV, CTX, split, run
from archive.chorale.generate import generate
from archive.chorale.eval_rules import RULES, check, count


class VoiceCodec:
    merges = []

    def __init__(self, sep, form=False):
        self.sep, self.form = sep, form     # form=True: 反復を開き、フェルマータの拍を BEATnF にする
        self.vocab = ["PAD", "EOS", "MAJOR", "MINOR"] + [f"BEAT{b}" for b in range(4)]
        notes = [None] + [(p, f) for p in range(24, 97) for f in (0, 1)]
        self.vocab += [(v, n) for v in (range(4) if sep else [0]) for n in notes]
        # 移調した曲の調。曲頭に置く。0のときは MAJOR / MINOR
        self.vocab += [f"{m}{k:+d}" for m in ("MAJOR", "MINOR") for k in range(-5, 7) if k]
        if form:
            self.vocab += [f"BEAT{b}F" for b in range(4)]
        self.id = {v: i for i, v in enumerate(self.vocab)}

    def encode(self, s):
        key = s.get("key", 0)
        out = [self.id[("MAJOR" if s["major"] else "MINOR") + (f"{key:+d}" if key else "")]]
        for i in s["play"] if self.form else range(len(s["beats"])):
            b, vs = s["beats"][i], s["voices"][i]
            out.append(self.id[f"BEAT{b}" + ("F" if self.form and s["fermata"][i] else "")])
            out += [self.id[(v if self.sep else 0, tuple(n) if n else None)] for v, n in enumerate(vs)]
        return out + [self.id["EOS"]]


def transpose(s, k):
    return dict(s, key=k, voices=[[[n[0] + k, n[1]] if n else None for n in vs] for vs in s["voices"]])


def parallels(x, voice, pitch):
    """次に置く声部voiceの各候補が、先に置いた声部と連続1・5・8度になるか。(曲数, 語彙) の真偽。

    直前の拍と今の拍の音程がどちらも完全5度(またはどちらも1・8度)で、両声部とも動くと違反(反進行も含む)。
    """
    now, before = pitch[None, :], pitch[x[:, -5]][:, None]
    bad = torch.zeros(len(x), len(pitch), dtype=torch.bool, device=x.device)
    for back in range(1, voice + 1):
        o_now, o_before = pitch[x[:, -back]][:, None], pitch[x[:, -back - 5]][:, None]
        i0, i1 = (before - o_before).abs() % 12, (now - o_now).abs() % 12
        sounding = (now >= 0) & (before >= 0) & (o_now >= 0) & (o_before >= 0)
        bad |= sounding & (i0 == i1) & ((i0 == 0) | (i0 == 7)) & (now != before) & (o_now != o_before)
    return bad


@torch.no_grad()
def sample(model, codec, n, major, temp=0.9, top_p=0.95, rules=True, prefix=None, max_new=10**9):
    """prefix: 曲の途中までのトークン列。渡すとその続きを書く。返す曲には prefix も含まれる。"""
    V, size = codec.vocab, len(codec.vocab)
    allow = torch.zeros(5, size, dtype=torch.bool, device=DEV)   # 0 = 拍かEOS、1..4 = 声部
    for i, v in enumerate(V):
        if isinstance(v, str):
            allow[0, i] = v.startswith("BEAT")
        else:
            for k in range(4):
                allow[k + 1, i] = not codec.sep or v[0] == k
    pitch = torch.tensor([-1 if isinstance(v, str) or v[1] is None else v[1][0] for v in V], device=DEV)
    x = torch.full((n, 1), codec.id["MAJOR" if major else "MINOR"], device=DEV)
    if prefix is not None:
        x = torch.tensor(prefix, device=DEV).expand(n, -1).clone()
    beat = torch.tensor([int(v[4]) if isinstance(v, str) and v.startswith("BEAT") else -1 for v in V], device=DEV)
    limit = min(model.ctx, x.shape[1] + max_new)
    done = torch.zeros(n, dtype=torch.bool, device=DEV)
    while x.shape[1] < limit and not done.all():
        slot = (x.shape[1] - 1) % 5
        with torch.autocast(DEV, dtype=torch.bfloat16):
            lg = model(x)[:, -1].float() / temp
        ok = allow[slot].expand(n, -1).clone()
        if slot == 0 and x.shape[1] > 1:
            ok &= beat[None, :] == (beat[x[:, -5]][:, None] + 1) % 4     # 拍は順番どおり
            ok[:, 1] = True
        if rules and slot >= 2 and x.shape[1] > 5:
            ok &= ~parallels(x, slot - 1, pitch)     # 休符と保留は常に残るので候補は空にならない
        p, o = lg.masked_fill(~ok, -1e9).softmax(-1).sort(-1, descending=True)
        p[p.cumsum(-1) - p > top_p] = 0
        t = o.gather(1, torch.multinomial(p, 1))[:, 0]
        done |= t == 1
        x = torch.cat([x, t.masked_fill(done, 0)[:, None]], 1)
    songs = []
    for r in x.tolist():
        s = dict(major=major, beats=[], steps=[], voices=[], fermata=[])
        for i in range(1, len(r) - 4, 5):
            if r[i] == 0 or 0 in r[i:i + 5]:
                break
            vs = [V[k][1] for k in r[i + 1:i + 5]]
            d = {}
            for q in vs:
                if q:
                    d[q[0]] = max(d.get(q[0], 0), q[1])
            s["beats"].append(int(V[r[i]][4])); s["fermata"].append(int(V[r[i]].endswith("F"))); s["voices"].append([list(q) if q else None for q in vs])
            s["steps"].append([list(a) for a in sorted(d.items())])
        songs.append(s)
    return songs


def count_voices(songs):
    """本物の声部で数えた禁則の割合(%)。"""
    c, n = dict.fromkeys(RULES, 0), 0
    for s in songs:
        for a, b in zip(s["voices"], s["voices"][1:]):
            if None in a or None in b:
                continue
            a, b = [q[0] for q in a], [q[0] for q in b]
            if a == b:
                continue
            n += 1
            hit = set()
            for i in range(4):
                for j in range(i + 1, 4):
                    for name, x in zip(RULES, check(a[i], b[i], a[j], b[j])):
                        if x and (not name.startswith("隠伏") or (i, j) == (0, 3)):
                            hit.add(name)
            for k in hit:
                c[k] += 1
    return n, {k: 100 * v / n for k, v in c.items()}


def show(name, r):
    print(f"  {name}: 移り{r[0]} " + " ".join(f"{k}{v:.1f}%" for k, v in r[1].items()), flush=True)


if __name__ == "__main__":
    import sys
    seed = int(sys.argv[1])
    songs = json.load(open(ROOT + "/data/chorales_beats.json"))
    train, val, _ = split(songs)
    aug = [transpose(s, k) for s in train for k in range(-5, 7)]
    codec = VoiceCodec(True, form=True)
    # 検証損失は1拍あたり。反復を開いたぶんの拍数で割り直して表示する
    loss, _, state = run(aug, val, 0, steps=6000, seed=seed, codec=codec, ctx=1536, rope=True, patience=1500)
    loss *= sum(len(s["beats"]) for s in val) / sum(len(s["play"]) for s in val)
    print(f"seed {seed} 開いた拍あたりの検証損失 {loss:.3f}")
    torch.save(dict(loss=loss, state=state, sep=True, form=True, ctx=1536, rope=True, train=[s["name"] for s in train],
                    val=[s["name"] for s in val]), f"{ROOT}/model_rope_{seed}.pt")
