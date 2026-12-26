"""2本のヴァイオリンと低音のモデル。使い方: python -m archive.trio.trio train rel|plain   /   python -m archive.trio.trio tune

曲 = 調 拍子 [BAR [POS 小節内の位置 (NOTE 声部・音高  DUR 長さ)+ ]* ]* EOS
同じ位置で始まる音は 低音→第2Vn→第1Vn の順。休符は書かない(音が無いことで表す)。
rel: 次の音を「同じ声部の直前の音から何半音動くか」でも予測する。高さを変えた動機の再現が、同じ動きの繰り返しになる。
"""
import json, math, os, random, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
from archive.chorale.train import Block, DEV, ROOT

LO, HI, K, CTX = 28, 104, 24, 1536
P = HI - LO


class Vocab:
    def __init__(self, songs):
        self.v = ["PAD", "EOS", "BAR"]
        self.v += [("KEY", k, m) for k in range(12) for m in (0, 1)]
        self.v += [("METER", m) for m in sorted({s["meter"] for s in songs})]
        self.v += [("DUR", d) for d in sorted({n[1] for s in songs for v in s["voices"] for n in v})]
        pos = {t[1] for s in songs for t in events(s) if t[0] == "POS"}
        self.v += [("POS", p) for p in sorted(pos)]
        self.note0 = len(self.v)
        self.v += [("NOTE", v, p) for v in range(3) for p in range(LO, HI)]
        self.id = {t: i for i, t in enumerate(self.v)}

    def encode(self, s, shift=0):
        out = [self.id[("KEY", (s["key"] + shift) % 12, int(s["major"]))], self.id[("METER", s["meter"])]]
        for t in events(s):
            out.append(self.id[("NOTE", t[1], t[2] + shift) if t[0] == "NOTE" else t])
        return out + [self.id["EOS"]]


def bar_len(meter):
    a, b = map(int, meter.split("/"))
    return 96 * a // b


def events(s):
    at = {}
    for v, ns in enumerate(s["voices"]):
        for a, d, p in ns:
            at.setdefault(a, []).append((v, p, d))
    out, times = [], sorted(at)
    i, bars = 0, s["bars"]
    for k, b in enumerate(bars):
        nxt = bars[k + 1] if k + 1 < len(bars) else 10**9
        off = max(0, bar_len(s["meter"]) - (nxt - b)) if k == 0 else 0      # 弱起は小節の後ろに寄せる
        out.append("BAR")
        while i < len(times) and times[i] < nxt:
            out.append(("POS", times[i] - b + off))
            for v, p, d in sorted(at[times[i]]):
                out += [("NOTE", v, p), ("DUR", d)]
            i += 1
    return out


class Trio(nn.Module):
    def __init__(self, vocab, note0, rel=True, d=256, layers=6, h=8, p=0.2, ap=0.0, harm=False):
        super().__init__()
        self.note0, self.rel, self.p, self.harm = note0, rel, p, harm
        self.tok, self.pitch, self.voice = nn.Embedding(vocab, d), nn.Embedding(P, d), nn.Embedding(3, d)
        self.step = nn.Embedding(2 * K + 2, d)
        self.blocks = nn.ModuleList(Block(d, h, p, rope=True) for _ in range(layers))
        for b in self.blocks:
            b.p = ap                       # 注意のドロップアウト
        self.norm, self.drop, self.move = nn.LayerNorm(d), nn.Dropout(p), nn.Linear(d, 2 * K + 1)
        if harm:                                    # 縦の響き: ほかの声部が最後に鳴らした音との音程(12種)
            self.chord, self.above = nn.Linear(d, 36), nn.Embedding(3 * 13, d)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0, 0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
        self.register_buffer("vp", torch.arange(3 * P), persistent=False)

    def table(self):
        note = self.pitch(self.vp % P) + self.voice(self.vp // P)
        return torch.cat([self.tok.weight[:self.note0], self.tok.weight[self.note0:] + note])

    def forward(self, x):
        E = self.table()
        n = x - self.note0
        isn, v, p = n >= 0, n.clamp(min=0) // P, n.clamp(min=0) % P
        t = torch.arange(x.shape[1], device=x.device).expand_as(x)
        # last[v]: その位置までに声部vが最後に鳴らした音。まだ無ければ -1
        last = []
        for k in range(3):
            i = torch.where(isn & (v == k), t, -1).cummax(1).values
            last.append(torch.where(i >= 0, p.gather(1, i.clamp(min=0)), -1))
        last = torch.stack(last, 2)
        h = E[x]
        if self.rel:
            before = torch.cat([torch.full_like(last[:, :1], -1), last[:, :-1]], 1).gather(2, v[..., None])[..., 0]
            s = torch.where(before >= 0, (p - before).clamp(-K, K) + K, 2 * K + 1)
            h = h + self.step(s) * isn[..., None]
        if self.harm:
            u = torch.arange(3, device=x.device)
            c = torch.where((last >= 0) & (u != v[..., None]), (p[..., None] - last) % 12, 12)
            h = h + self.above(c + 13 * u).sum(2) * isn[..., None]
        h = self.drop(h)
        for b in self.blocks:
            h = b(h)
        h = self.norm(h)
        out = h @ E.T
        if self.rel:
            m = F.pad(self.move(h), (0, 1))                                   # 最後の列 = 0 (届かない動き)
            j = torch.arange(P, device=x.device) - last[..., None]            # B,T,3,P
            j = torch.where((last[..., None] >= 0) & (j.abs() <= K), j + K, 2 * K + 1).flatten(2)
            out = torch.cat([out[..., :self.note0], out[..., self.note0:] + m.gather(2, j)], -1)
        if self.harm:
            w = self.chord(h).unflatten(-1, (3, 12))                          # 声部uから見た12音程の点
            j = (torch.arange(P, device=x.device) - last[..., None]) % 12     # B,T,u,P
            c = w.gather(3, j) * (last[..., None] >= 0)
            c = c.sum(2, keepdim=True) - c                                    # 声部vには自分以外の2声の分を足す
            out = torch.cat([out[..., :self.note0], out[..., self.note0:] + c.flatten(2)], -1)
        return out


def split(songs):
    works = sorted({s["work"] for s in songs if s["work"].startswith(("corelli-", "vivaldi-"))})
    random.Random(0).shuffle(works)
    val = set(works[:5])
    return ([s for s in songs if s["work"] not in val and s["work"] != "bwv1043"],
            [s for s in songs if s["work"] in val], [s for s in songs if s["work"] == "bwv1043"])


def crop(ids, rng):
    """長い曲は小節の頭から切り出す。調と拍子は必ず先頭に付ける。"""
    if len(ids) <= CTX:
        return ids
    starts = [i for i, t in enumerate(ids) if t == 2 and i <= len(ids) - CTX // 2]
    i = rng.choice(starts)
    return ids[:2] + ids[i:i + CTX - 2]


def pad(seqs):
    x = torch.zeros(len(seqs), max(map(len, seqs)), dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)
    return x.to(DEV)


def ce(model, x, red):
    with torch.autocast(DEV, dtype=torch.bfloat16):
        lg = model(x[:, :-1])
    return F.cross_entropy(lg.float().flatten(0, 1), x[:, 1:].flatten(), ignore_index=0, reduction=red)


@torch.no_grad()
def evaluate(model, seqs, note0):
    model.eval()
    tot = sum(ce(model, pad([s[:CTX]]), "sum").item() for s in seqs)
    model.train()
    return tot / sum(sum(t >= note0 for t in s[:CTX]) for s in seqs)


def fit(model, pick, valseqs, note0, steps, lr, every, name, warm=200, patience=10**9, bs=12, seed=0):
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.98))
    best, state, t0 = (1e9, 0), None, time.time()
    for step in range(1, steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr * min(step / warm, 0.5 * (1 + math.cos(math.pi * step / steps)) + 0.02)
        loss = ce(model, pad([crop(pick(rng), rng) for _ in range(bs)]), "mean")
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % every == 0:
            v = evaluate(model, valseqs, note0)
            print(f"{name} {step} 学習{loss.item():.3f}/トークン 検証{v:.3f}/音 {time.time() - t0:.0f}秒", flush=True)
            if v < best[0]:
                best, state = (v, step), {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
            elif step - best[1] >= patience:
                break
    return best, state


if __name__ == "__main__":
    songs = json.load(open(ROOT + "/data/trio.json"))
    train, val, bach = split(songs)
    vocab = Vocab(songs)
    enc = lambda ss: [[vocab.encode(s, k) for k in range(-5, 7)] for s in ss]
    tr, va, ba = enc(train), [vocab.encode(s) for s in val], enc(bach)
    torch.manual_seed(0)
    if sys.argv[1] == "train":
        # 使い方: trio.py train 名前 d 層 ドロップアウト 注意のドロップアウト
        name, d, L, p, ap = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
        cfg = dict(rel=True, d=d, layers=L, p=p, ap=ap, harm=True)
        print(f"学習{len(train)} 検証{len(val)}楽章 語彙{len(vocab.v)} {cfg}", flush=True)
        m = Trio(len(vocab.v), vocab.note0, **cfg).to(DEV); m.train()
        best, state = fit(m, lambda r: r.choice(r.choice(tr)), va, vocab.note0, 5000, 6e-4, 250, name, patience=1000)
        print("最良", name, best, flush=True)
        torch.save(dict(state=state, cfg=cfg, loss=best[0], val=[s["name"] for s in val]), f"{ROOT}/trio_{name}.pt")
    else:
        ck = torch.load(f"{ROOT}/trio_{sys.argv[2]}.pt", weights_only=True)
        m = Trio(len(vocab.v), vocab.note0, **ck["cfg"]).to(DEV); m.load_state_dict(ck["state"]); m.train()
        # 半分をBWV 1043、半分をトリオ・ソナタから取り、丸暗記を抑える
        pick = lambda r: r.choice(r.choice(ba if r.random() < 0.5 else tr))
        b0 = [s[5] for s in ba]
        print("仕上げ前 BWV1043", evaluate(m, b0, vocab.note0), "検証", evaluate(m, va, vocab.note0), flush=True)
        fit(m, pick, va, vocab.note0, 300, 1e-4, 50, "tune", warm=30)
        print("仕上げ後 BWV1043", evaluate(m, b0, vocab.note0), "検証", evaluate(m, va, vocab.note0), flush=True)
        torch.save(dict(state={k: t.cpu() for k, t in m.state_dict().items()}, cfg=ck["cfg"], val=ck["val"]), f"{ROOT}/trio_{sys.argv[2]}_bach.pt")
