# music-llm

A small language model that writes piano scores one note at a time.

## Purpose

The goal is a language model for music: a plain GPT that learns from scores by predicting the next token.
No rules of music are written into generation. When the output is weak, the fix goes into the data, the token format, the model or the training.

An earlier attempt used hand-written counterpoint rules. It matched Bach on many statistics and was still unpleasant to listen to, so it was dropped. That code is kept in `archive/`.

## Listen

The two best pieces so far, unedited:

- [Vivaldi-style concerto (MP3)](https://huggingface.co/knoguchi/music-llm/resolve/main/samples/vivaldi_00.mp3)
- [Bach-style fugue (MP3)](https://huggingface.co/knoguchi/music-llm/resolve/main/samples/bach_00.mp3)

Players are on the [Hugging Face page](https://huggingface.co/knoguchi/music-llm#samples).

## Layout

| Folder | Contents |
|---|---|
| `music_llm/data/` | Turn MIDI into tokens, build tags, align scores with harmonic analyses, label harmony |
| `music_llm/models/` | Model definitions and training |
| `music_llm/compose/` | Write pieces with a trained model |
| `music_llm/eval/` | Measurements |
| `midi/` | Generated pieces |
| `archive/chorale/` | First experiments: four-part Bach chorales, one token per beat |
| `archive/trio/` | Rule-guided fugues for two violins and bass |

Checkpoints are on [Hugging Face](https://huggingface.co/knoguchi/music-llm). Datasets are not included. Comments, log messages and tag names are in Japanese.

## Design

### Tokens

Each time the set of sounding notes changes, the model writes a position and then every sounding note, lowest first.

| ID | Meaning |
|---|---|
| 0–3 | PAD, BOS, EOS, BAR |
| 4–99 | Position in the bar, in 1/12 of a quarter note |
| 100–275 | 88 piano keys × (sustain, attack) |

A chord is a run of note tokens, so chords do not enlarge the vocabulary.

### Model

A decoder-only transformer with 25M parameters: 8 layers, width 512, 8 heads, RoPE, RMSNorm and SwiGLU. Training pieces are transposed at random by −5 to +6 semitones.

### Stages

Each stage was added to fix a weakness in the one before.

1. **`gpt`**: next-token prediction on whole scores.
2. **`phrase`**: takes a phrase and writes a piece around it. Writing starts at the bar holding the phrase, then goes back to fill in the opening.
3. **`form`**: takes tags (composer, era, genre and so on) and writes an outline first, then a beat-level reduction, then all the notes.
4. **`plan`**: the current model. It writes a harmony plan for the whole piece, then the notes.

```
tags [phrase]
  -> plan:  for each bar, key, Roman numerals, note density, whether the theme enters
  -> notes: for each bar, its chords again, then the notes
```

The tags are also added to the input at every position, so they do not fade as the piece gets longer.

### Harmony labels

The plan needs harmony for every training piece, and only a small set has been analysed by people.

1. `pairs` aligns 713 scores with human Roman-numeral analyses from When in Rome.
2. `analyse` learns to read harmony from a score. On 94 held-out pieces it gets the key right 86% of the time, and key, degree and applied chord all right 65% of the time.
3. `label_harmony` runs it over all 47,937 training pieces.

`roman` is a separate small model that writes Roman numerals only. It was used to test whether harmony can be learned from the human analyses alone.

## Setup

Requires Python 3.13, an NVIDIA GPU, `fluidsynth` with `/usr/share/sounds/sf2/FluidR3_GM.sf2`, and `ffmpeg`. Developed on an RTX 4070 Ti SUPER (16 GB).

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch numpy music21 symusic
```

Run every command from the repository root.

### Trained models

```bash
pip install huggingface_hub
hf download knoguchi/music-llm --include "*.pt" --local-dir .
```

With these, the commands under [Inference](#inference) work without the training data, except continuing Bach openings.

### Data (for training)

| Source | Used for | Location |
|---|---|---|
| [PDMX](https://zenodo.org/records/15571083): `PDMX.csv`, `mid.tar.gz` | Training scores | `data/pdmx/` |
| [When in Rome](https://github.com/MarkGotham/When-in-Rome) | Human harmonic analyses | `data/harmony/When-in-Rome/` |
| [bach-370-chorales](https://github.com/craigsapp/bach-370-chorales) | Chorale scores for the analyses | `data/bach/bach-370-chorales/` |

```bash
python -m music_llm.data.corpus all          # MIDI -> tokens
cp data/pdmx/all.npz data/pdmx/tokens.npz    # same data, the name the gpt stage reads
python -m music_llm.data.corpus star4 4      # only pieces rated 4 stars or more
python -m music_llm.data.meta                # tags
```

## Training

Checkpoints are saved in the repository root. To reproduce the current model:

```bash
python -m music_llm.models.gpt pretrain 10           # gpt_pretrain.pt
python -m music_llm.models.form train 20000 gpt_form # starts from gpt_pretrain
python -m music_llm.data.pairs
python -m music_llm.models.analyse train 5000        # analyse.pt
python -m music_llm.data.label_harmony               # harmony for all pieces
python -m music_llm.models.plan train 20000 gpt_plan # starts from gpt_form
```

| Stage | Time |
|---|---|
| `gpt pretrain` | 59 min |
| `form` | 51 min |
| `plan` | 103 min |

Optional stages:

```bash
python -m music_llm.models.gpt star 3          # continue on highly rated pieces
python -m music_llm.models.gpt bach 5          # then on Bach only
python -m music_llm.models.phrase train STEPS  # phrase-conditioned model
python -m music_llm.models.phrase around STEPS gpt_around
python -m music_llm.models.roman train 900     # Roman numerals only
```

## Inference

Each command writes `.mid` and `.mp3` files to `out/`, so create that folder first.

```bash
mkdir -p out

# Current model: tags, with an optional phrase after " | "
python -m music_llm.compose.from_plan gpt_plan make NAME "作曲者:vivaldi;曲種:協奏曲"
python -m music_llm.compose.from_plan gpt_plan make NAME \
  "作曲者:bach;曲種:フーガ;拍子:4;長短調:短調 | 4/4 E5:.5 F5:.5 E5:.5 D5:.5 E5:2"

# Outline model
python -m music_llm.compose.from_tags gpt_form NAME "曲種:賛美歌;長さ:〜16小節"

# From nothing, or continuing held-out Bach openings
python -m music_llm.compose.sample gpt_pretrain NAME 4
python -m music_llm.compose.sample gpt_bach NAME 4 1.0 bach
```

A phrase is a time signature followed by `pitch:beats`, with `-` for a rest and `|` for a barline.

| Tag | Meaning | Examples |
|---|---|---|
| `作曲者` | Composer | `bach`, `vivaldi`, `beethoven`, `chopin` |
| `曲種` | Genre | `フーガ` fugue, `協奏曲` concerto, `ソナタ` sonata, `ワルツ` waltz, `夜想曲` nocturne, `賛美歌` hymn |
| `拍子` | Quarter notes per bar (`plan` only) | `2`, `3`, `4`, `6` |
| `長短調` | Mode | `長調` major, `短調` minor |
| `長さ` | Length | `〜16小節` up to 16 bars, `〜64小節` up to 64 bars |

## Generated MIDI

The pieces are unedited model output. The notes come from one listener.

### [`midi/harmony_plan_no_phrase/`](midi/harmony_plan_no_phrase): current model, tags only

| File | Listening notes |
|---|---|
| [Bach-style fugue](midi/harmony_plan_no_phrase/01_bach_fugue.mid) | Quite good. The harmony sounds real, but there is no overall arc |
| [Chopin-style waltz](midi/harmony_plan_no_phrase/00_chopin_waltz.mid) | Harmony much improved, some Chopin-like sounds. The melody is a mess, with glissando-like bursts |
| [Piazzolla-style](midi/harmony_plan_no_phrase/02_piazzolla.mid) | Harmony holds together but it feels random. Some build-up in the middle |
| [Hymn](midi/harmony_plan_no_phrase/03_hymn.mid) | Random |

### [`midi/harmony_plan/`](midi/harmony_plan): current model

Pieces 00–03 were given the phrase E–F–E–D–E.

| File | Listening notes |
|---|---|
| [Vivaldi-style concerto](midi/harmony_plan/06_vivaldi_concerto.mid) | The best of this set |
| [Beethoven-style sonata](midi/harmony_plan/05_beethoven_sonata.mid) | Not bad |
| [Waltz](midi/harmony_plan/00_chopin_waltz.mid), [fugue](midi/harmony_plan/01_bach_fugue.mid), [Piazzolla-style](midi/harmony_plan/02_piazzolla.mid), [hymn](midi/harmony_plan/03_hymn.mid), [nocturne](midi/harmony_plan/04_chopin_nocturne.mid) | A mess |

### [`midi/outline/`](midi/outline): the earlier `form` model

The same seven requests. Little tension or release in any of them. The Vivaldi-style concerto was the best here too, and the Beethoven-style sonata gets stuck repeating itself.

### [`midi/continuation/`](midi/continuation): real openings continued by the model

| File | Notes |
|---|---|
| [00](midi/continuation/00_bach.mid), [01](midi/continuation/01_bach.mid), [02](midi/continuation/02_bach.mid), [03](midi/continuation/03_bach.mid) | The first four bars are from Bach pieces held out of training. 00 "feels real Bach" |
| [Chopin, Grande valse brillante](midi/continuation/04_chopin_grande_valse.mid) | The opening is Chopin's. This piece is in the training data, and the first 8 bars the model adds are mostly recalled from it |

## Results

What the harmony plan changed, measured on batches of generated pieces:

| Request | `form` | `plan` | Real pieces |
|---|---|---|---|
| Minor key → piece is in minor | 40% | 71% | 76–92% |
| Waltz → three beats in a bar | 40% | 50% | 88% |
| Waltz plus the meter tag `拍子:3` → three beats | – | 12 of 12 | – |

The two real-piece figures for minor come from the two ways the mode was measured.
None of the eleven `plan` pieces shares a run of 25 notes with the training set, even transposed.

## Known problems

- **No large-scale form.** The plan is written bar by bar, so nothing describes a statement, development, climax and return.
- **Glissando-like bursts.** In the waltz, 35% of the gaps between onsets are 1/12 of a beat. In real Chopin waltzes it is 5%. The likely source is MIDI playback, which expands ornaments into many short notes.
- **32nd notes do not fit the 1/12 grid.**
- **Phrases are often lost.** Of the four `plan` pieces given a phrase, one reproduced it fully.
- **Some pieces stop before their plan ends.**

The next step would be to rebuild the data from PDMX's MusicXML, keep ornaments as symbols, and add a section-level plan above the bar-level one.
