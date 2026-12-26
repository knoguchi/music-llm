"""保存済みモデルで、規則あり・なしの生成をバッハと比べ、規則ありの曲をMIDIに書き出す。"""
import json, sys
import torch
from archive.chorale.voices import GPT, ROOT, DEV, VoiceCodec, sample, count, count_voices, show
from archive.chorale.generate import write_midi, stats

ck = torch.load(ROOT + "/model_voices.pt", weights_only=True)
c = VoiceCodec(True)
m = GPT(len(c.vocab)).to(DEV); m.load_state_dict(ck["state"]); m.eval()
real = json.load(open(ROOT + "/data/chorales_beats.json"))
train = [[json.dumps(x) for x in s["steps"]] for s in real if s["name"] in set(ck["train"])]


def extra(songs):
    v = [b for s in songs for b in s["voices"]]
    mv = [abs(a[k][0] - b[k][0]) for s in songs for a, b in zip(s["voices"], s["voices"][1:]) for k in range(4) if a[k] and b[k] and a[k][0] != b[k][0]]
    return (f"  休符{100 * sum(n is None for b in v for n in b) / (4 * len(v)):.1f}% 跳躍(長3度超){100 * sum(d > 4 for d in mv) / len(mv):.0f}% "
            f"声部交差{100 * sum(q != sorted(q) for b in v for q in [[n[0] for n in b if n]]) / len(v):.1f}%")


for name in ("バッハ", "規則なし", "規則あり"):
    if name == "バッハ":
        songs = [s for s in real if s["name"] in set(ck["val"])]
    else:
        torch.manual_seed(0)
        songs = [s for k in (True, False) for s in sample(m, c, 48, k, rules=name == "規則あり")]
    print(name); show("声部", count_voices(songs)); show("低い順", count(songs)); print(extra(songs))
    print(" ", stats([s for s in songs if s["steps"][-1]], train), flush=True)
for k in (True, False):
    for i, s in enumerate([s for s in songs if s["major"] == k][:16]):
        write_midi(s, f"{ROOT}/out/rules_{'major' if k else 'minor'}_{i:02d}.mid")
