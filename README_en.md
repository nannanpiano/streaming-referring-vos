# Streaming Referring Video Object Segmentation

[中文](README.md) | English

Given a natural-language sentence and a video that arrives frame by frame,
segment the objects the sentence refers to on every frame, without access to
future frames.

**Status:** work in progress. The repository holds two systems:

- **The online system** (new): SAM 3 follows every object of the referred kind; Sa2VA,
  a model trained for referring segmentation, judges again and again, on frames already
  seen, which object the sentence means; a decision layer accumulates these judgements as
  evidence, and a state machine decides when to confirm a target and when it was wrong and
  must be switched. See [docs/online_en.md](docs/online_en.md). **Its decision layer is
  covered by unit and end-to-end tests, but the system has not yet been run on the real
  models.**
- **The baseline** (below): a general vision-language model picks tracks from numbered frames.

Neither needs training.

## The online system

| Part | What it does | Code |
|---|---|---|
| Tracking | SAM 3 follows every object of the referred kind, strictly frame by frame | `rvos.streaming` |
| Judge | Sa2VA, shown 5 frames between frame 0 and now, returns a mask on the current frame | `rvos.sa2va_judge` |
| Evidence and state machine | masks become votes for tracks by coverage; evidence accumulates; undecided / tentative / confirmed; switches; hidden targets kept; event triggers; judge-mask fallback | `rvos.online` |
| Motion and position memory | position, size, displacement and time in view of every track, camera motion removed | `rvos.archive`, `rvos.camera` |
| Online measures | identity accuracy, time to confirm, switches, recovery after an injected fault | `rvos.online_metrics` |

Only SAM 3 and Sa2VA need a GPU. Once each has been run and its results cached, evaluation,
ablations, tuning and rendering run on a CPU. Why caching keeps the setting online is
explained in [docs/online_en.md](docs/online_en.md).

## The baseline

Every instance of the referred kind of object is kept as an explicit, numbered
track, and a vision-language model is asked which tracks the sentence means.
Both models are used frozen; nothing is trained.

1. **First frame.** Qwen2.5-VL reads the sentence and the frame, and gives a
   short noun phrase naming the kind of object ("elephant", "red car").
2. **Every frame.** SAM 3 detects every instance of the phrase and tracks the
   instances it already knows. Detections and tracks are matched by
   `rvos.association`, which replaces SAM 3's own matching step, so that an
   instance keeps one track id.
3. **Every 8 frames.** Qwen2.5-VL is shown the current frame and three earlier
   ones, 4 frames apart, with each track outlined and numbered, and names the
   tracks the sentence refers to.
4. **Output.** The mask of a frame is the union of the masks of the tracks named
   last. Each answer replaces the one before it.

The pipeline is strictly causal: `rvos.streaming` drives SAM 3 one frame at a
time and exposes only the newest frame to it.

## Results of the baseline

MeViS `valid_u`, a random sample of 150 of its 907 expressions (seed 0):

| Expressions | Count | J | F | J&F | Upper bound J&F |
|---|---|---|---|---|---|
| All | 150 | 0.544 | 0.603 | 0.573 | 0.833 |
| One referred object | 111 | 0.531 | 0.594 | 0.562 | 0.838 |
| Several referred objects | 31 | 0.597 | 0.655 | 0.626 | 0.773 |
| No referred object | 8 | 0.525 | 0.525 | 0.525 | 1.000 |

The upper bound is the score the baseline would have got had it chosen, among
the tracks it followed, the ones that best match the annotation. The gap to it
is lost in choosing tracks, not in segmenting or tracking them.

Things to keep in mind when reading these numbers:

- They follow the MeViS protocol: every frame counts from the first one, against
  annotations written by someone who had watched the whole video. A streaming
  method cannot know on early frames what only later frames show.
- The language model's answers are sensitive to how the tracks are drawn.
  Changing the outline width by one pixel changed its answers on most of a
  24-expression subset and moved J&F by about 0.03.
- Speed is about 0.3 s per frame on one NVIDIA L40, with both models on the same
  card (about 24 GB).

To reproduce:

```bash
python scripts/evaluate_mevis.py \
    --split data/mevis/valid_u \
    --output outputs/valid_u_sample150/baseline \
    --sample 150
```

## Setup

See [docs/setup_en.md](docs/setup_en.md).

## Usage

Segment what a sentence refers to in a video (a video file or a directory of
frames):

```bash
python scripts/segment_referring.py \
    --video data/mevis/valid_u/JPEGImages/d56a6ec78cfa \
    --sentence "The elephant facing us and then turning around to walk away." \
    --output outputs/elephant_turning
```

Evaluate on MeViS and write `scores.json`, with the scores, the upper bound and
the language model's answers for every expression:

```bash
python scripts/evaluate_mevis.py \
    --split data/mevis/valid_u --output outputs/valid_u_sample150/baseline --sample 150
```

Render an evaluation run as annotated videos and a web page that shows, for each
expression, what the language model was shown at each question and what it
answered:

```bash
python scripts/render_gallery.py \
    --split data/mevis/valid_u \
    --scores outputs/valid_u_sample150/baseline/scores.json \
    --output outputs/valid_u_sample150/baseline/gallery
```

Track every instance of a noun phrase, without a sentence:

```bash
python scripts/track_instances.py \
    --video third_party/sam3/assets/videos/bedroom.mp4 \
    --phrase "child" \
    --output outputs/bedroom_child
```

## Repository layout

```
scripts/       command-line entry points and setup scripts
src/rvos/
    online system
    online.py         context frames, votes, evidence, state machine, variants
    online_metrics.py online measures
    sa2va_judge.py    the Sa2VA judge
    caches.py         cached tracks and judge answers
    archive.py        track archive (motion and position memory)
    camera.py         camera motion estimation
    tracking
    association.py    matching detections to tracks
    sam3_model.py     SAM 3 with that matching step swapped in
    streaming.py      frame-by-frame driver for SAM 3
    instances.py      the instances of one frame
    baseline
    language.py       prompts for the vision-language model, and reading its answers
    referring.py      the baseline pipeline
    evaluation.py     evaluation of the baseline
    rendering.py      annotated videos of the baseline
    shared
    metrics.py        J and F
    scoring.py        per-frame scores, hindsight-best tracks
    mevis.py          reading a MeViS split, choosing expressions
    cli.py            expression-selection options shared by scripts
    frames.py         reading a directory of frames
    rle.py            run-length encoding of masks
    video_io.py       reading and writing video
    visualization.py  drawing tracks on frames
tests/         unit tests (test_online*.py and others need no GPU)
docs/          documentation
```

## Tests

```bash
pytest
```

## Acknowledgements

This work builds on [SAM 3](https://github.com/facebookresearch/sam3) (SAM
License) and [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL), and is evaluated
on [MeViS](https://github.com/henghuiding/MeViS) (CC BY-NC-SA 4.0). None of their
code, weights or data is included in this repository.
