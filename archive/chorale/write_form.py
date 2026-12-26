"""model_form.pt で96曲を書き、先頭16曲ずつと、直後の繰り返しがある曲をMIDIに書き出す。"""
import json, os
import torch
from archive.chorale.eval_form import load, repeats, ROOT, sample
from archive.chorale.voices import count_voices, show
from archive.chorale.generate import write_midi, stats
ck, c, m = load(ROOT + "/model_form.pt"); torch.manual_seed(0)
real = json.load(open(ROOT + "/data/chorales_beats.json"))
train = [[json.dumps(x) for x in s["steps"]] for s in real if s["name"] in set(ck["train"])]
songs = [s for k in (True, False) for s in sample(m, c, 48, k)]
show("声部", count_voices(songs)); print(" ", stats([s for s in songs if s["steps"][-1]], train))
for i, s in enumerate(songs):
    r, name = repeats(s["voices"]), f"form_{'major' if s['major'] else 'minor'}_{i % 48:02d}"
    if r or i % 48 < 16:
        write_midi(s, f"{ROOT}/out/{name}{'_AA' if r else ''}.mid")
    if r:
        print(name, "開始", r[0], "長さ", r[1], "回数", r[2], "全", len(s["voices"]), "主音終止", s["steps"][-1] and s["steps"][-1][0][0] % 12 == (0 if s["major"] else 9))
