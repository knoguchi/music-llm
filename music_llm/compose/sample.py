"""GPTに続きを書かせてMP3にする。確率どおりに次のIDを選ぶだけで、規則は入れない。

使い方: python -m music_llm.compose.sample モデル 出力名 [曲数] [温度] [bach]
bach を付けると、学習に使っていないバッハの曲の冒頭4小節を渡して続きを書かせる。付けなければ最初から書かせる。
"""
import os, subprocess, sys, time
import numpy as np
import torch
from music_llm.data.corpus import ROOT, NOTE0, POS0, decode
from music_llm.models.gpt import GPT, Data, DEV


def load(name):
    ck = torch.load(f"{ROOT}/{name}.pt", weights_only=True)
    m = GPT(**ck["cfg"]).to(DEV); m.load_state_dict(ck["state"]); m.eval()
    return m, ck


@torch.no_grad()
def write(m, prompts, new, temp=1.0, top_p=0.98, stop=2, plain=None, guide=1.0):
    """長さの違う冒頭を1つずつ読み込み、続きをまとめて書く。
    plain = タグを隠した冒頭。渡すと、タグを見せた予測と隠した予測の差を guide 倍に強める (classifier-free guidance)。"""
    k = len(prompts)
    if plain is not None and guide != 1: prompts = prompts + plain
    c = m.cfg; n = len(prompts); L = max(map(len, prompts))
    assert all(len(p) == L for p in prompts), "冒頭の長さを揃える"
    size = L + new
    caches = [(torch.zeros(n, c["h"], size, c["d"] // c["h"], device=DEV, dtype=torch.bfloat16),
               torch.zeros(n, c["h"], size, c["d"] // c["h"], device=DEV, dtype=torch.bfloat16)) for _ in range(c["layers"])]
    x = torch.tensor(np.array(prompts), device=DEV, dtype=torch.long)
    two = n > k; out, done, start, cur = [x[:k]], torch.zeros(k, dtype=torch.bool, device=DEV), 0, x
    for i in range(new):
        with torch.autocast(DEV, dtype=torch.bfloat16):
            lg = m(cur, caches, start)[:, -1].float()
        start += cur.shape[1]
        if two:
            c1, c0 = lg.log_softmax(-1).chunk(2); lg = c0 + guide * (c1 - c0)
            lg = lg.masked_fill(c1.softmax(-1) < 1e-4, -1e9)      # タグを見せた予測がほぼ0の音は選ばない
        p, o = (lg / temp).softmax(-1).sort(-1, descending=True)
        p[p.cumsum(-1) - p > top_p] = 0
        t = o.gather(1, torch.multinomial(p, 1)); t[done] = 0
        done |= t[:, 0] == stop
        out.append(t); cur = torch.cat([t, t]) if two else t
        if i % 64 == 0 and done.all(): break
    return [[k for k in r if k != 0] for r in torch.cat(out, 1).tolist()]


def midi(ids, path, bpm=100, lens=()):
    notes, L = decode(ids, lens)
    ev = []
    for a, b, p in notes:
        ev += [(a * 40, 1, p, 88 if a % L == 0 else 80), (b * 40 - 8, 0, p, 0)]
    def vlq(k):
        r = [k & 127]
        while k := k >> 7: r.append(k & 127 | 128)
        return bytes(reversed(r))
    d, t = b"\x00\xff\x51\x03" + (60_000_000 // bpm).to_bytes(3, "big") + b"\x00\xc0\x00", 0
    for a, on, p, v in sorted(ev):
        d += vlq(a - t) + bytes([0x90 if on else 0x80, p, v]); t = a
    d += b"\x00\xff\x2f\x00"
    open(path, "wb").write(b"MThd\x00\x00\x00\x06\x00\x00\x00\x01\x01\xe0MTrk" + len(d).to_bytes(4, "big") + d)
    return notes


def render(base):
    subprocess.run(["fluidsynth", "-ni", "-q", "-g", "0.5", "-F", base + ".wav", "-r", "44100", "/usr/share/sounds/sf2/FluidR3_GM.sf2", base + ".mid"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    e = subprocess.run(["ffmpeg", "-nostdin", "-i", base + ".wav", "-af", "volumedetect", "-f", "null", "-"], capture_output=True, text=True).stderr
    peak = float(e.split("max_volume:")[1].split("dB")[0])
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", base + ".wav", "-af", f"volume={-1 - peak}dB", "-b:a", "160k", base + ".mp3"], check=True)
    os.remove(base + ".wav")


if __name__ == "__main__":
    model, name = sys.argv[1], sys.argv[2]
    n, temp, bach = int(sys.argv[3]) if len(sys.argv) > 3 else 8, float(sys.argv[4]) if len(sys.argv) > 4 else 1.0, "bach" in sys.argv[5:]
    m, ck = load(model); torch.manual_seed(0); t = time.time()
    if bach:
        d = Data(ROOT + "/data/pdmx/tokens.npz"); songs = []
        for i in d.bval:
            s = d.song(i); b = np.nonzero(s == 3)[0]
            if len(b) > 12: songs.append((s, int(b[4])))
        outs = [write(m, [s[:k].tolist()], 2000, temp)[0] for s, k in songs[:n]]
    else:
        outs = write(m, [[1]] * n, 3000, temp)
    os.makedirs(ROOT + "/out", exist_ok=True)
    for i, r in enumerate(outs):
        # 列として壊れている所: 音が低い順でない、位置が戻る
        base = f"{ROOT}/out/{name}_{i:02d}"; notes = midi(r, base + ".mid"); render(base)
        print(i, f"{len(r)}トークン {r.count(3)}小節 {len(notes)}音 {'終止まで' if r[-1] == 2 else '途中'}", flush=True)
    print(f"{time.time() - t:.0f}秒 step {ck['step']}")
