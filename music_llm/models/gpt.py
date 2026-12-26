"""普通のGPT。音ごとのIDの列の、次の1つを当てる学習だけをする。

使い方: python -m music_llm.models.gpt speed | python -m music_llm.models.gpt pretrain 周回数 | python -m music_llm.models.gpt star 周回数 | python -m music_llm.models.gpt bach 周回数
"""
import hashlib, math, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from music_llm.data.corpus import ROOT, NOTE0, VOCAB

CTX, DEV = 2048, "cuda"


class Block(nn.Module):
    def __init__(self, d, h, p):
        super().__init__()
        self.h, self.p = h, p
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.up, self.down = nn.Linear(d, 8 * d // 3 * 2, bias=False), nn.Linear(8 * d // 3, d, bias=False)
        self.drop = nn.Dropout(p)

    def forward(self, x, rot, cache=None):
        B, T, D = x.shape
        q, k, v = (y.view(B, T, self.h, -1).transpose(1, 2) for y in self.qkv(self.n1(x)).chunk(3, -1))
        c, s = rot
        turn = lambda y: torch.cat([y[..., 0::2] * c - y[..., 1::2] * s, y[..., 0::2] * s + y[..., 1::2] * c], -1)
        q, k = turn(q), turn(k)
        if cache is not None:                                   # (K, V, これまでの長さ)
            K, V, n = cache
            K[:, :, n:n + T], V[:, :, n:n + T] = k, v
            k, v = K[:, :, :n + T], V[:, :, :n + T]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(B, T, D)))
        g, u = self.up(self.n2(x)).chunk(2, -1)
        return x + self.drop(self.down(F.silu(g) * u))


class GPT(nn.Module):
    def __init__(self, d=512, layers=8, h=8, p=0.1, vocab=VOCAB):
        super().__init__()
        self.cfg = dict(d=d, layers=layers, h=h, p=p, vocab=vocab)
        self.tok = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, h, p) for _ in range(layers))
        self.norm = nn.RMSNorm(d)
        for n, m in self.named_modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0, 0.02 / math.sqrt(2 * layers) if n.endswith(("out", "down")) else 0.02)
        f = 1 / 10000 ** (torch.arange(0, d // h, 2).float() / (d // h))
        a = torch.arange(8192).float()[:, None] * f
        self.register_buffer("cos", a.cos(), persistent=False); self.register_buffer("sin", a.sin(), persistent=False)

    def forward(self, x, caches=None, start=0):
        h = self.tok(x)
        rot = self.cos[start:start + x.shape[1]], self.sin[start:start + x.shape[1]]
        for i, b in enumerate(self.blocks):
            h = b(h, rot, None if caches is None else (*caches[i], start))
        return self.norm(h) @ self.tok.weight.T


class Data:
    """曲の列。周回ごとに曲順を混ぜ、曲ごとに -5〜+6 半音の移調をかけて、つなげて切る。"""

    def __init__(self, path):
        z = np.load(path)
        self.ids, self.size, self.bach, val = z["ids"], z["size"], z["bach"], z["val"]
        self.off = np.r_[0, np.cumsum(self.size)]
        i = np.arange(len(self.size))
        bv = self.bach & (i % 20 == 7)                          # バッハの検証曲
        self.train, self.val, self.bval = i[~val & ~bv], i[val & ~self.bach], i[bv]
        self.btrain = i[self.bach & ~bv & ~val]

    def song(self, i):
        return self.ids[self.off[i]:self.off[i + 1]]

    def rated(self, which, path):
        """which のうち、path (星4つ以上の曲だけの列) にも入っている曲。検証曲は which に無いので混ざらない。"""
        z = np.load(path); off, ids = np.r_[0, np.cumsum(z["size"])], z["ids"]
        h = {hashlib.md5(ids[a:b].tobytes()).digest() for a, b in zip(off[:-1], off[1:])}
        return np.array([i for i in which if hashlib.md5(self.song(i).tobytes()).digest() in h])

    def epoch(self, which, rng):
        out = []
        for i in rng.permutation(which):
            s = self.song(i).astype(np.int16); m = s >= NOTE0
            k = int(rng.integers(-5, 7))
            if s[m].min() + 2 * k < NOTE0 or s[m].max() + 2 * k >= VOCAB:
                k = 0
            out.append(np.where(m, s + 2 * k, s))
        x = torch.from_numpy(np.concatenate(out).astype(np.int16))
        n = (len(x) - 1) // CTX
        j = int(rng.integers(0, len(x) - n * CTX))
        return x[j:j + n * CTX + 1]


def loss_of(m, x, red="mean"):
    with torch.autocast(DEV, dtype=torch.bfloat16):
        lg = m(x[:, :-1])
    return F.cross_entropy(lg.float().flatten(0, 1), x[:, 1:].flatten(), ignore_index=0, reduction=red)


@torch.no_grad()
def evaluate(m, data, which):
    m.eval(); tot = n = 0
    seqs = [data.song(i)[:CTX + 1] for i in which]
    for i in range(0, len(seqs), 16):
        b = seqs[i:i + 16]
        x = torch.zeros(16, CTX + 1, dtype=torch.long)          # 形を揃えて再コンパイルを避ける
        for j, s in enumerate(b): x[j, :len(s)] = torch.from_numpy(s.astype(np.int64))
        tot += loss_of(m, x.to(DEV), "sum").item(); n += sum(len(s) - 1 for s in b)
    m.train()
    return tot / n


def groups(m, lr):
    big = [p for p in m.parameters() if p.dim() > 1]; small = [p for p in m.parameters() if p.dim() == 1]
    return torch.optim.AdamW([dict(params=big, weight_decay=0.1), dict(params=small, weight_decay=0)], lr=lr, betas=(0.9, 0.95), fused=True)


def fit(m, data, which, epochs, lr, bs, name, warm, every, seed=0, floor=0.05):
    f, opt, rng = torch.compile(m), groups(m, lr), np.random.default_rng(seed)
    per = (int(data.size[which].sum()) - 1) // CTX // bs
    total, step, t0, best = int(per * epochs), 0, time.time(), 1e9
    print(f"{name}: {sum(p.numel() for p in m.parameters()) / 1e6:.1f}Mパラメータ {total}ステップ", flush=True)
    while step < total:
        x = data.epoch(which, rng); n = (len(x) - 1) // CTX
        order = rng.permutation(n)
        for a in range(0, n - bs + 1, bs):
            b = torch.stack([x[j * CTX:j * CTX + CTX + 1] for j in order[a:a + bs]]).long().pin_memory().to(DEV, non_blocking=True)
            step += 1
            for g in opt.param_groups:
                g["lr"] = lr * min(step / warm, floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * step / total)))
            l = loss_of(f, b); opt.zero_grad(set_to_none=True); l.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            if step % every == 0 or step == total:
                v, bv = evaluate(f, data, data.val), evaluate(f, data, data.bval)
                print(f"{name} {step}/{total} 学習{l.item():.3f} 検証{v:.3f} バッハ{bv:.3f} {(time.time() - t0) / 60:.1f}分", flush=True)
                key = bv if name == "bach" else v
                if key < best:
                    best = key
                    torch.save(dict(state=m.state_dict(), cfg=m.cfg, val=v, bach=bv, step=step), f"{ROOT}/gpt_{name}.pt")
            if step >= total: break


if __name__ == "__main__":
    torch.manual_seed(0); torch.set_float32_matmul_precision("high")
    if sys.argv[1] == "speed":
        for cfg in (dict(d=512, layers=8), dict(d=640, layers=10, h=10)):
            m = GPT(**cfg).to(DEV); f = torch.compile(m); opt = groups(m, 1e-4)
            for bs in (16,):
                x = torch.randint(3, VOCAB, (bs, CTX + 1), device=DEV)
                for i in range(25):
                    if i == 5: torch.cuda.synchronize(); t = time.time()
                    l = loss_of(f, x); opt.zero_grad(); l.backward(); opt.step()
                torch.cuda.synchronize()
                print(cfg, f"{sum(p.numel() for p in m.parameters()) / 1e6:.1f}M bs{bs} {20 * bs * CTX / (time.time() - t) / 1e3:.0f}k トークン/秒 {torch.cuda.max_memory_allocated() / 1e9:.1f}GB", flush=True)
            del m, f, opt; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    elif sys.argv[1] == "pretrain":
        d = Data(ROOT + "/data/pdmx/tokens.npz")
        print("学習", len(d.train), "検証", len(d.val), "バッハ検証", len(d.bval), flush=True)
        fit(GPT().to(DEV), d, d.train, float(sys.argv[2]), 6e-4, 16, "pretrain", 500, 1000)
    elif sys.argv[1] in ("star", "bach"):
        # 星4つ以上の曲だけで続きを学習し、最後にその中のバッハだけで仕上げる
        name = sys.argv[1]
        d = Data(ROOT + "/data/pdmx/tokens.npz")
        w = d.rated(d.btrain if name == "bach" else d.train, ROOT + "/data/pdmx/star4.npz")
        ck = torch.load(f"{ROOT}/gpt_{'star' if name == 'bach' else 'pretrain'}.pt", weights_only=True)
        m = GPT(**ck["cfg"]).to(DEV); m.load_state_dict(ck["state"])
        print(name, len(w), "曲", d.size[w].sum(), "トークン 元の検証", round(ck["val"], 3), "バッハ", round(ck["bach"], 3), flush=True)
        fit(m, d, w, float(sys.argv[2]), 1e-4 if name == "bach" else 2e-4, 16, name, 50, 20 if name == "bach" else 200)
