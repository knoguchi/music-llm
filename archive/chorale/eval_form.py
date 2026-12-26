"""「2回繰り返したら次は変わる」を学んだかを測る。使い方: python -m archive.chorale.eval_form モデル

1. 検証曲を部分ごとに分けた予測損失: 1回目のA、2回目のA、B
2. 検証曲のAを1回 / 2回聞かせて続きを書かせ、またAに戻る割合
3. 何もないところから書いた曲に、直後の繰り返しがあるか、3回目があるか
"""
import json, sys
import torch, torch.nn.functional as F
from archive.chorale.voices import GPT, ROOT, DEV, VoiceCodec, sample

L = 8          # 頭の8拍で同じ部分に戻ったかを見る


def load(path):
    ck = torch.load(path, weights_only=True)
    c = VoiceCodec(True, form=ck.get("form", False))
    m = GPT(len(c.vocab), ctx=ck.get("ctx", 1024), rope=ck.get("rope", False)).to(DEV); m.load_state_dict(ck["state"]); m.eval()
    return ck, c, m


def same(a, b):
    """2つの拍の列で、音高が一致する割合。"""
    hit = [(x and x[0]) == (y and y[0]) for p, q in zip(a, b) for x, y in zip(p, q)]
    return sum(hit) / max(len(hit), 1)


def repeats(v, lo=8, th=0.85):
    """直後にそのまま繰り返される一番長い部分 (開始, 長さ, 続けて鳴る回数)。"""
    best = None
    for n in range(len(v) // 2, lo - 1, -1):
        for i in range(len(v) - 2 * n + 1):
            if same(v[i:i + n], v[i + n:i + 2 * n]) >= th:
                k = 2
                while i + (k + 1) * n <= len(v) and same(v[i:i + n], v[i + k * n:i + (k + 1) * n]) >= th:
                    k += 1
                return i, n, k
    return best


def describe(songs):
    r = [repeats(s["voices"]) for s in songs]
    hit = [x for x in r if x]
    return (f"直後の繰り返しがある曲 {len(hit)}/{len(songs)}  うち曲頭から {sum(x[0] <= 1 for x in hit)}  "
            f"ちょうど2回 {sum(x[2] == 2 for x in hit)}  3回以上 {sum(x[2] > 2 for x in hit)}  "
            f"長さの中央 {sorted(x[1] for x in hit)[len(hit) // 2] if hit else 0}拍")


if __name__ == "__main__":
    ck, c, m = load(sys.argv[1])
    val = [s for s in json.load(open(ROOT + "/data/chorales_beats.json")) if s["name"] in set(ck["val"])]
    torch.manual_seed(0)
    if c.form:
        aab = [s for s in val if s["order"] == ["A", "A", "B"]]
        tot = {k: [0.0, 0] for k in ("A1回目", "A2回目", "B")}
        back = {1: [0, 0], 2: [0, 0]}
        for s in aab:
            ids = c.encode(s)
            n = s["form"].count("A") // 2
            with torch.no_grad():
                lg = m(torch.tensor([ids[:-1]], device=DEV))[0].float()
            nll = F.cross_entropy(lg, torch.tensor(ids[1:], device=DEV), reduction="none")
            for k, a, b in (("A1回目", 0, n), ("A2回目", n, 2 * n), ("B", 2 * n, len(s["play"]))):
                tot[k][0] += nll[5 * a:5 * b].sum().item(); tot[k][1] += b - a
            A = [s["voices"][i] for i in s["play"][:L]]
            for times in (1, 2):
                out = sample(m, c, 16, s["major"], prefix=ids[:1 + 5 * n * times], max_new=5 * L)
                for o in out:
                    new = o["voices"][n * times:]
                    back[times][1] += 1
                    back[times][0] += len(new) == L and same(new, A) >= 0.7
        print(f"検証曲のAAB {len(aab)}曲  損失(nat/拍) " + "  ".join(f"{k} {a / b:.2f}" for k, (a, b) in tot.items()))
        for t, (a, b) in back.items():
            print(f"Aを{t}回聞かせた後、またAの頭に戻る {100 * a / b:.0f}% ({a}/{b})")
        print("実際の検証曲:", describe([dict(voices=[s["voices"][i] for i in s["play"]]) for s in val]))
    gen = [s for k in (True, False) for s in sample(m, c, 48, k)]
    print("生成96曲    :", describe(gen), f" 平均{sum(len(s['voices']) for s in gen) / len(gen):.0f}拍", flush=True)
