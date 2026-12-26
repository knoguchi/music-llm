"""小さなGPTを学習する。使い方: python -m archive.chorale.train [統合回数 ...]  複数渡すと比べて一番良いものを保存する。"""
import collections, json, math, os, random, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
from archive.chorale.bpe import BPE

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CTX = 1024


def rotate(x):
    """RoPE: 位置を相対的な距離として注意に入れる。"""
    T, D = x.shape[-2:]
    f = 1.0 / 10000 ** (torch.arange(0, D, 2, device=x.device).float() / D)
    a = torch.arange(T, device=x.device).float()[:, None] * f
    c, s, (u, v) = a.cos().to(x.dtype), a.sin().to(x.dtype), x.chunk(2, -1)
    return torch.cat([u * c - v * s, u * s + v * c], -1)


class Block(nn.Module):
    def __init__(self, d, h, p, rope=False):
        super().__init__()
        self.h, self.p, self.rope = h, 0.0 if rope else p, rope   # RoPE版は注意のドロップアウトなし
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(p)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = (y.view(B, T, self.h, -1).transpose(1, 2) for y in self.qkv(self.n1(x)).chunk(3, -1))
        if self.rope:
            q, k = rotate(q), rotate(k)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.mlp(self.n2(x)))


class GPT(nn.Module):
    def __init__(self, vocab, d=192, layers=4, h=6, p=0.3, ctx=CTX, rope=False):
        super().__init__()
        self.ctx = ctx
        self.tok, self.pos = nn.Embedding(vocab, d), None if rope else nn.Embedding(ctx, d)
        self.drop = nn.Dropout(p)
        self.blocks = nn.ModuleList(Block(d, h, p, rope) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.apply(self.init)

    @staticmethod
    def init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0, 0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        h = self.tok(x)
        if self.pos is not None:
            h = h + self.pos(torch.arange(x.shape[1], device=x.device))
        h = self.drop(h)
        for b in self.blocks:
            h = b(h)
        return self.norm(h) @ self.tok.weight.T


def split(songs, frac=0.1, seed=0):
    """同じ曲の別版が学習側と検証側に分かれないよう、4拍の並びを2割以上共有する曲を同じ組にする。"""
    grams = [{json.dumps(s["steps"][i:i + 4]) for i in range(len(s["steps"]) - 3)} for s in songs]
    parent = list(range(len(songs)))
    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for i in range(len(songs)):
        for j in range(i):
            if len(grams[i] & grams[j]) >= 0.2 * min(len(grams[i]), len(grams[j])):
                parent[find(i)] = find(j)
    groups = collections.defaultdict(list)
    for i in range(len(songs)):
        groups[find(i)].append(i)
    order = list(groups.values())
    random.Random(seed).shuffle(order)
    val = []
    while len(val) < frac * len(songs):
        val += order.pop()
    return [songs[i] for g in order for i in g], [songs[i] for i in sorted(val)], len(groups)


def batch(seqs):
    n = max(map(len, seqs))
    x = torch.zeros(len(seqs), n, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)
    return x.to(DEV)


def loss_of(model, x, reduction):
    lg = model(x[:, :-1]).float()
    return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), ignore_index=0, reduction=reduction)


def run(train, val, merges, steps=2500, seed=0, codec=None, ctx=CTX, rope=False, patience=500):
    torch.manual_seed(seed); rng = random.Random(seed)
    bpe = codec or BPE(train, merges)
    tr, va = [bpe.encode(s) for s in train], [bpe.encode(s) for s in val]
    assert max(map(len, tr + va)) <= ctx, max(map(len, tr + va))
    beats = sum(len(s["steps"]) for s in val)
    model = GPT(len(bpe.vocab), ctx=ctx, rope=rope).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1, betas=(0.9, 0.98))
    best, state, t0 = (1e9, 0), None, time.time()
    vx = batch(va)
    for step in range(1, steps + 1):
        for g in opt.param_groups:
            g["lr"] = 1e-3 * min(step / 100, 0.5 * (1 + math.cos(math.pi * step / steps)) + 0.02)
        with torch.autocast(DEV, dtype=torch.bfloat16):
            loss = loss_of(model, batch(rng.sample(tr, 24)), "mean")
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % 50 == 0:
            model.eval()
            with torch.no_grad():
                v = loss_of(model, vx, "sum").item() / beats
            model.train()
            if v < best[0]:
                best, state = (v, step), {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
            elif step - best[1] >= patience:
                break
    print(f"統合{len(bpe.merges):5d}回 語彙{len(bpe.vocab):5d} 1拍{sum(map(len, va)) / beats:.2f}トークン "
          f"検証損失 {best[0]:.3f} nat/拍 (step {best[1]}) {time.time() - t0:.0f}秒", flush=True)
    return best[0], bpe, state


if __name__ == "__main__":
    songs = json.load(open(ROOT + "/data/chorales_beats.json"))
    train, val, ng = split(songs)
    print(f"学習{len(train)}曲 検証{len(val)}曲 (組 {ng})", flush=True)
    res = [run(train, val, int(m)) for m in (sys.argv[1:] or ["0"])]
    loss, bpe, state = min(res, key=lambda r: r[0])
    torch.save(dict(state=state, merges=len(bpe.merges), loss=loss, vocab=bpe.vocab,
                    train=[s["name"] for s in train], val=[s["name"] for s in val]), ROOT + "/model.pt")
    print("保存 model.pt 統合", len(bpe.merges))
