"""曲を生成し、MIDIに書き出して、実際のコラールと統計を比べる。使い方: python -m archive.chorale.generate [曲数] [温度]"""
import json, os, struct, sys
import torch
from archive.chorale.bpe import SPECIAL
from archive.chorale.train import GPT, ROOT, DEV, CTX


@torch.no_grad()
def generate(model, vocab, n, major, temp, top_p=0.95):
    idx = {v: i for i, v in enumerate(vocab)}
    low = torch.tensor([999 if isinstance(v, str) else v[0][0] for v in vocab], device=DEV)
    x = torch.full((n, 1), idx["MAJOR" if major else "MINOR"], device=DEV)
    last = [None] * n   # いまの拍で最後に置いた音高。None = 曲頭
    beat, done = [None] * n, [False] * n
    while x.shape[1] < CTX and not all(done):
        lg = model(x)[:, -1].float() / temp
        for i in range(n):
            ok = torch.zeros(len(vocab), dtype=torch.bool, device=DEV)
            if done[i]:
                ok[0] = True
            elif beat[i] is None:
                ok[[idx[f"BEAT{b}"] for b in range(4)]] = True
            else:
                ok = (low > last[i]) & (low < 999)          # 音は低い順
                if last[i] >= 0:                             # 1音以上置いたら次の拍へ進める
                    ok[idx[f"BEAT{(beat[i] + 1) % 4}"]] = True
                    ok[idx["EOS"]] = True
            lg[i][~ok] = -1e9
        p, o = lg.softmax(-1).sort(-1, descending=True)
        p[p.cumsum(-1) - p > top_p] = 0
        t = o.gather(1, torch.multinomial(p, 1))
        x = torch.cat([x, t], 1)
        for i, k in enumerate(t[:, 0].tolist()):
            v = vocab[k]
            if v in ("EOS", "PAD"):
                done[i] = True
            elif isinstance(v, str):
                beat[i], last[i] = int(v[4]), -1
            else:
                last[i] = v[-1][0]
    songs = []
    for r, fin in zip(x.tolist(), done):
        s = dict(major=major, beats=[], steps=[], finished=fin)
        for k in r[1:]:
            v = vocab[k]
            if isinstance(v, str):
                if v.startswith("BEAT"):
                    s["beats"].append(int(v[4])); s["steps"].append([])
            else:
                s["steps"][-1] += [list(n) for n in v]
        songs.append(s)
    return songs


def notes_of(song):
    """(開始拍, 終了拍, 音高)。前の拍で鳴っていないサスティーンは、裏拍で入った音として半拍前から鳴らす。"""
    out, live = [], {}
    for t, st in enumerate(song["steps"]):
        now = {}
        for p, f in st:
            if f == 0 and p in live:
                now[p] = live.pop(p)
            else:
                now[p] = t if f or t == 0 else t - 0.5
        out += [(a, t, p) for p, a in live.items()]
        live = now
    end = len(song["steps"])
    return sorted(out + [(a, end + 1, p) for p, a in live.items()])


def write_midi(song, path, bpm=80):
    ev = []
    for a, b, p in notes_of(song):
        ev += [(int(a * 480), 1, p), (int(b * 480) - 10, 0, p)]
    def vlq(n):
        b = [n & 127]
        while n := n >> 7:
            b.append(n & 127 | 128)
        return bytes(reversed(b))
    d, t = b"\x00\xff\x51\x03" + struct.pack(">I", 60_000_000 // bpm)[1:] + b"\x00\xc0\x13", 0
    for a, on, p in sorted(ev):
        d += vlq(a - t) + bytes([0x90 if on else 0x80, p, 80 if on else 0]); t = a
    d += b"\x00\xff\x2f\x00"
    open(path, "wb").write(b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480) + b"MTrk" + struct.pack(">I", len(d)) + d)


def longest_copy(song, train):
    """学習曲と完全に一致する連続拍数の最大値。"""
    a, best = [json.dumps(x) for x in song["steps"]], 0
    for tr in train:
        prev = [0] * (len(tr) + 1)
        for x in a:
            cur = [0] + [prev[j] + 1 if x == y else 0 for j, y in enumerate(tr)]
            best = max(best, max(cur)); prev = cur
    return best


def stats(songs, train):
    n = sum(len(s["steps"]) for s in songs)
    notes = [(p, f) for s in songs for st in s["steps"] for p, f in st]
    scale = {0, 2, 4, 5, 7, 9, 11}
    orphan = sus = 0
    for s in songs:
        for a, b in zip(s["steps"], s["steps"][1:]):
            for p, f in b:
                if f == 0:
                    sus += 1; orphan += p not in {q for q, _ in a}
    tonic = sum(s["steps"][-1][0][0] % 12 == (0 if s["major"] else 9) for s in songs)
    copies = sorted(longest_copy(s, train) for s in songs)
    return (f"平均{n / len(songs):.0f}拍 1拍{len(notes) / n:.2f}音 サスティーン{100 * sum(f == 0 for _, f in notes) / len(notes):.0f}% "
            f"(前拍に無い音{100 * orphan / max(sus, 1):.0f}%) 臨時記号{100 * sum(p % 12 not in scale for p, _ in notes) / len(notes):.1f}% "
            f"主音で終わる{tonic}/{len(songs)} 学習曲との最長一致 中央{copies[len(copies) // 2]}拍 最大{copies[-1]}拍")


if __name__ == "__main__":
    n, temp = int(sys.argv[1]) if len(sys.argv) > 1 else 16, float(sys.argv[2]) if len(sys.argv) > 2 else 0.9
    torch.manual_seed(0)
    ck = torch.load(ROOT + "/model.pt", weights_only=True)
    model = GPT(len(ck["vocab"])).to(DEV); model.load_state_dict(ck["state"]); model.eval()
    real = json.load(open(ROOT + "/data/chorales_beats.json"))
    train = [[json.dumps(x) for x in s["steps"]] for s in real if s["name"] in set(ck["train"])]
    val = [s for s in real if s["name"] in set(ck["val"])]
    os.makedirs(ROOT + "/out", exist_ok=True)
    gen = []
    for major in (True, False):
        for i, s in enumerate(generate(model, ck["vocab"], n // 2, major, temp)):
            gen.append(s)
            write_midi(s, f"{ROOT}/out/{'major' if major else 'minor'}_{i:02d}.mid")
    write_midi(val[0], f"{ROOT}/out/real_{val[0]['name']}.mid")
    print("終止記号まで到達", sum(s["finished"] for s in gen), "/", len(gen))
    print("バッハ(検証曲):", stats(val, train))
    print("生成          :", stats(gen, train))
