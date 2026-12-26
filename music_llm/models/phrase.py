"""フレーズを渡すと、それを含む曲を書くモデルの学習。

並び: [PHRASE] フレーズ [SEP] 曲   当てさせるのは SEP より後だけ。
フレーズは曲の中の2〜8小節で、半分は旋律(いちばん上で打鍵された音の線)だけにする。
どこに置くか、どう伴奏するか、いつ戻すかは教えない。

使い方: python -m music_llm.models.phrase show | python -m music_llm.models.phrase train ステップ数 | python -m music_llm.models.phrase more ステップ数 (gpt_phrase1 から続ける)
        python -m music_llm.models.phrase around ステップ数 出力名   [PHRASE] フレーズ [SEP] フレーズの小節から曲の終わりまで [MID] 曲の頭からフレーズの手前まで [END]
"""
import math, sys, time
import numpy as np
import torch, torch.nn.functional as F
from music_llm.data.corpus import ROOT, NOTE0, POS0, VOCAB
from music_llm.models.gpt import GPT, Data, CTX, DEV, groups

PHRASE, SEP, MID, END = range(VOCAB, VOCAB + 4)
AROUND = "around" in sys.argv
RECUR = 0.8 if "more" in sys.argv or AROUND else 0.5                    # 何度も戻ってくる所からフレーズを選ぶ割合


def melody(ids):
    """いちばん上で打鍵された音だけの線。伸びている間はそのまま、切れたら休み。"""
    out, cur, i, ids = [], None, 0, [int(x) for x in ids]
    while i < len(ids):
        x = ids[i]; i += 1
        if x == 3:
            out.append(3)
        elif POS0 <= x < NOTE0:
            j = i
            while j < len(ids) and ids[j] >= NOTE0: j += 1
            ns, i = ids[i:j], j
            top = ns[-1] if ns else None
            if top is not None and (top - NOTE0) % 2:            # 上の音が打鍵された
                out += [x, top]; cur = (top - NOTE0) // 2
            elif cur is not None and all((n - NOTE0) // 2 != cur or (n - NOTE0) % 2 for n in ns):
                out.append(x); cur = None                        # 旋律の音が切れた
    return out


def cut(song, room, rng):
    """曲(長ければ一部分)と、その中のフレーズを選んで並べる。返り値は (列, 当てさせる所)。"""
    bars = np.nonzero(song == 3)[0]
    a = 0
    if len(song) > room - 100 and rng.random() < 0.5:            # 長い曲は途中からも見せる
        a = int(bars[rng.integers(0, max(1, len(bars) - 8))])
    if AROUND:                                                   # 曲の終わりは必ず見せる。収まらない曲は後ろの方だけ
        a = 0
        if len(song) > room - 200:
            late = bars[len(song) - bars <= room - 200]
            if not len(late): return None
            a = int(late[0])
    for _ in range(8):
        body = song[a:a + room - 2]
        b = np.r_[np.nonzero(body == 3)[0], len(body)]
        n = int(rng.integers(2, 9))
        if len(b) - 1 <= n: return None
        count = len(b) - 1 - n
        if rng.random() < RECUR:                                 # 多くは、曲の中で何度も出てくる小節から選ぶ
            key = [body[b[k]:b[k + 1]].tobytes() for k in range(count)]
            w = np.array([key.count(k) for k in key], float) if count <= 400 else np.ones(count)
            k = int(rng.choice(count, p=w / w.sum()))
        else:
            k = int(rng.integers(0, count))
        ph = body[b[k]:b[k + n]]
        if rng.random() < 0.5:
            ph = np.array(melody(ph), np.int64)
        if ((ph >= NOTE0) & (ph % 2 == 1)).sum() < 4 or len(ph) > min(500, room // 3): continue
        if AROUND:
            if len(body) + len(ph) + 4 > room: continue
            x = np.concatenate([[PHRASE], ph, [SEP], body[b[k]:], [MID], body[:b[k]], [END]]); y = np.ones(len(x), bool); y[:len(ph) + 2] = False
            return x, y
        body = body[:room - 2 - len(ph)]
        if b[k + n] > len(body): continue                        # フレーズが切り落とされた
        x = np.concatenate([[PHRASE], ph, [SEP], body]); y = np.ones(len(x), bool); y[:len(ph) + 2] = False
        return x, y
    return None


def row(data, songs, p, rng, shift=True):
    """何曲分かを1行 (CTX+1) に詰める。"""
    X, Y, room, miss = [], [], CTX + 1, 0
    while room >= 300 and miss < 20:
        s = data.song(int(rng.choice(songs, p=p))).astype(np.int64)
        c = cut(s, room, rng)
        if c is None: miss += 1; continue
        x, y = c; m = (x >= NOTE0) & (x < VOCAB); k = int(rng.integers(-5, 7)) if shift else 0
        if x[m].min() + 2 * k >= NOTE0 and x[m].max() + 2 * k < VOCAB: x = np.where(m, x + 2 * k, x)
        X.append(x); Y.append(y); room -= len(x)
    x = np.concatenate(X + [np.zeros(room, np.int64)]); y = np.concatenate(Y + [np.zeros(room, bool)])
    return x, y


class Rows(torch.utils.data.IterableDataset):
    def __init__(self, data, songs, w):
        self.data, self.songs, self.p = data, songs, w / w.sum()

    def __iter__(self):
        i = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(1000 + (i.id if i else 0))
        cdf = np.cumsum(self.p); songs = self.songs
        class R:                                                 # 重み付きの選択を速くする
            def __getattr__(s, k): return getattr(rng, k)
            def choice(s, a, p=None): return songs[min(np.searchsorted(cdf, rng.random()), len(songs) - 1)] if a is songs else rng.choice(a, p=p)
        q = R()
        while True:
            yield row(self.data, songs, self.p, q)


def weights(data, songs):
    """長い曲は長さに応じて、星4つ以上の曲は4倍、選ばれやすくする。"""
    star = np.isin(songs, data.rated(songs, ROOT + "/data/pdmx/star4.npz"))
    w = np.ceil(data.size[songs] / 1800) * np.where(star, 4, 1)
    if "more" in sys.argv or AROUND:                                       # 曲全体が収まる曲を中心に。長い曲は合計で2割
        long = data.size[songs] > 1700
        w = np.where(star, 4.0, 1.0); w[long] *= 0.25 * w[~long].sum() / w[long].sum()
    return w, star


def loss_of(m, x, y, red="mean"):
    with torch.autocast(DEV, dtype=torch.bfloat16):
        lg = m(x[:, :-1])
    t = torch.where(y[:, 1:], x[:, 1:], 0)
    return F.cross_entropy(lg.float().flatten(0, 1), t.flatten(), ignore_index=0, reduction=red)


def pairs(data, songs):
    """検証用: 1行1曲。正しいフレーズ、別の曲のフレーズ、フレーズなし の3通り。"""
    rng = np.random.default_rng(7); C = []
    for i in songs:
        c = cut(data.song(i)[:1500].astype(np.int64), CTX + 1, rng)
        if c: C.append((c[0][~c[1]], c[0][c[1]]))
    out = {}
    for name in ("正しい", "別の曲", "なし"):
        X = np.zeros((len(C), CTX + 1), np.int64); Y = np.zeros_like(X, bool)
        for j, (ph, body) in enumerate(C):
            h = ph if name == "正しい" else C[(j + 1) % len(C)][0] if name == "別の曲" else np.array([PHRASE, SEP])
            x = np.r_[h, body][:CTX + 1]; X[j, :len(x)] = x; Y[j, len(h):len(x)] = True
        out[name] = torch.from_numpy(X), torch.from_numpy(Y)
    return out


@torch.no_grad()
def evaluate(m, val):
    m.eval(); r = {}
    for k, (X, Y) in val.items():
        n = len(X) // 16 * 16
        r[k] = sum(loss_of(m, X[i:i + 16].to(DEV), Y[i:i + 16].to(DEV), "sum").item() for i in range(0, n, 16)) / Y[:n].sum().item()
    m.train(); return r


def text(ids):
    N = "C C# D D# E F F# G G# A A# B".split(); o = []
    for x in map(int, ids):
        o.append({3: "|", 1: "BOS", 2: "EOS", PHRASE: "[フレーズ", SEP: "]"}.get(x) or (f"@{x - POS0}" if x < NOTE0 else N[((x - NOTE0) // 2 + 21) % 12] + str(((x - NOTE0) // 2 + 21) // 12 - 1) + ("" if (x - NOTE0) % 2 else "~")))
    return " ".join(o)


if __name__ == "__main__":
    torch.manual_seed(0); torch.set_float32_matmul_precision("high")
    d = Data(ROOT + "/data/pdmx/tokens.npz")
    if sys.argv[1] == "show":
        rng = np.random.default_rng(3); t = time.time(); n = 0; mel = 0; L = []
        for i in rng.choice(d.train, 300):
            c = cut(d.song(i).astype(np.int64), CTX + 1, rng)
            if c is None: n += 1; continue
            x, y = c; ph = x[1:(~y).sum() - 1]; body = x[y]; L.append(len(ph))
            s = set(range(0)); z = body.tobytes()
            whole = ph.astype(np.int64).tobytes() in z; mel += not whole
            if len(L) <= 3: print(text(x[:len(ph) + 2 + 60]), "\n")
        print("作れない", n, "/300 旋律だけ", mel, "フレーズの長さ中央", int(np.median(L)), "最大", max(L), f"{(time.time() - t) / 300 * 1e3:.1f}ms/曲")
    else:
        steps = int(sys.argv[2]); NAME = sys.argv[3] if AROUND else ""
        w, star = weights(d, d.train); print("学習曲", len(d.train), "星4つ以上が選ばれる割合 %.0f%%" % (100 * w[star].sum() / w.sum()), flush=True)
        dl = iter(torch.utils.data.DataLoader(Rows(d, d.train, w), batch_size=16, num_workers=8, prefetch_factor=4, pin_memory=True))
        ck = torch.load(ROOT + ("/gpt_phrase_last.pt" if AROUND else "/gpt_phrase1.pt" if "more" in sys.argv else "/gpt_pretrain.pt"), weights_only=True)
        m = GPT(**{**ck["cfg"], "vocab": VOCAB + (4 if AROUND else 2)}); st = m.state_dict()
        for k, v in ck["state"].items():
            if k == "tok.weight": st[k][:len(v)] = v
            else: st[k] = v
        m.load_state_dict(st); m.to(DEV); f, lr, t0 = torch.compile(m), 3e-4, time.time(); opt = groups(m, lr)
        val = pairs(d, np.r_[d.val, d.bval]); best = 1e9
        print("開始時", {k: round(v, 3) for k, v in evaluate(f, val).items()}, flush=True)
        for i in range(1, steps + 1):
            x, y = (z.to(DEV, non_blocking=True) for z in next(dl))
            for g in opt.param_groups: g["lr"] = lr * min(i / 200, 0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * i / steps)))
            l = loss_of(f, x, y); opt.zero_grad(set_to_none=True); l.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            if i % 1000 == 0 or i == steps:
                r = evaluate(f, val)
                print(f"{i}/{steps} 学習{l.item():.3f} 検証 " + " ".join(f"{k}{v:.3f}" for k, v in r.items()) + f" {(time.time() - t0) / 60:.1f}分", flush=True)
                if r["正しい"] < best and steps >= 500:
                    best = r["正しい"]; torch.save(dict(state=m.state_dict(), cfg=m.cfg, step=i, val=r), f"{ROOT}/{NAME}_best.pt" if AROUND else ROOT + "/gpt_phrase.pt")
                torch.save(dict(state=m.state_dict(), cfg=m.cfg, step=i, val=r), f"{ROOT}/{NAME}.pt" if AROUND else ROOT + "/gpt_phrase_last.pt")
        import os; sys.stdout.flush(); os._exit(0)                 # データ準備役の後片付けを待たない
