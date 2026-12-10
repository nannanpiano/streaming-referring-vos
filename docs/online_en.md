# The online system: how to run it

[中文](online.md) | English

How to run the online system on a machine with GPUs: check the judge model, cache
results, evaluate, find examples and render presentation videos.

## What the system does

On every frame:

1. **SAM 3 follows every object of the referred kind**, one numbered track each (`rvos.streaming`).
2. **A judge says what the sentence refers to**: Sa2VA, a model trained for referring
   segmentation, is shown 5 frames chosen between frame 0 and the current frame (dense
   near the present, sparse far back) and returns a mask on the current frame
   (`rvos.sa2va_judge`).
3. **The decision layer** (`rvos.online`) turns the judge's mask into votes for tracks
   by coverage, accumulates them as evidence, and runs a state machine:
   - **undecided / tentative / confirmed**: before confirmation, the current leader is output;
   - **switch (correction)**: a confirmed target is replaced only when another track leads
     on two answers in a row that saw new frames;
   - **hidden**: an occluded target keeps its identity; only after a long absence is it
     lost, and then it may be replaced at once;
   - **event triggers**: a new track, the target hidden or back, a jump in its area, or
     evidence pointing away from it make the judge be asked sooner;
   - **judge-mask fallback**: if the judge points twice in a row outside every track
     (SAM 3 missed the target), the judge's own mask is output.

Used as its authors intend, Sa2VA decides once from the first 5 frames and propagates
that decision to the end, never revising it. That is the "decide once" baseline.

## Why caches

Only SAM 3 and Sa2VA need a GPU, and they may need different software versions. Each is
run once and its results stored:

| Step | Script | Needs | Produces |
|---|---|---|---|
| 1 | `scripts/cache_tracks.py` | GPU, SAM 3 environment | every track on every frame |
| 2 | `scripts/cache_judge.py` | GPU, Sa2VA environment | the judge's mask at each time t from frames 0..t; and its default use |
| 3 | `scripts/evaluate_online.py` | CPU | scores and online measures of every variant |
| 4 | `scripts/find_examples.py`, `scripts/render_online.py` | CPU | examples to show and three-panel videos |

This keeps the setting online: the cached tracks of frame t are what SAM 3 output from
frames 0..t, and each judge answer records the frames it saw, none later than the frame
it is about, which is checked when the answers are read.

## Environments

### SAM 3 (step 1)

```bash
bash scripts/setup_env.sh
conda activate rvos
```

On a recent driver (e.g. A100s), use a newer PyTorch build:

```bash
TORCH_INDEX=https://download.pytorch.org/whl/cu126 bash scripts/setup_env.sh
```

Weights: SAM 3 with `bash scripts/download_weights.sh`; Qwen2.5-VL-7B (it proposes the
noun phrase for SAM 3 on frame 0) as in [setup_en.md](setup_en.md).

### Sa2VA (step 2)

**These steps follow the Sa2VA model card and code and have not been tested on our
machines yet.**

```bash
conda create -n sa2va python=3.11 -y
conda activate sa2va
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install "transformers>=4.57,<5" accelerate qwen-vl-utils timm pycocotools opencv-python-headless scikit-image pillow numpy
pip install -e . --no-deps
huggingface-cli download ByteDance/Sa2VA-Qwen3-VL-4B-SAM3 --local-dir checkpoints/Sa2VA-Qwen3-VL-4B-SAM3
```

Set `HF_ENDPOINT=https://hf-mirror.com` if Hugging Face is not reachable. On version
conflicts, follow the dependencies of the official repository (github.com/bytedance/Sa2VA,
`uv sync --extra=latest`).

## Day one: check the judge

```bash
python scripts/check_judge.py --split data/mevis/valid_u --sample 10 --seed 1 \
    --model checkpoints/Sa2VA-Qwen3-VL-4B-SAM3 --output results/check_judge
```

It prints, per expression, the J&F of the default use and of the causal use, seconds per
call and peak GPU memory, and saves the last frame with both masks (orange: default; cyan:
causal). Look for: no errors; default J&F clearly above 0.57 (our previous system); causal
J&F not much below default; about a second per call or less.

## Caching

Use two disjoint sets: a tuning set (50 random expressions, seed 1) to set thresholds,
and a report set (150 random expressions, seed 0) for the final numbers.

```bash
conda activate rvos
for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$i python scripts/cache_tracks.py --split data/mevis/valid_u \
        --sample 150 --seed 0 --cache-dir cache/valid_u --shard $i/4 > logs/tracks_$i.log 2>&1 &
done; wait

conda activate sa2va
for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$i python scripts/cache_judge.py --split data/mevis/valid_u \
        --sample 150 --seed 0 --cache-dir cache/valid_u --mode both --shard $i/4 \
        > logs/judge_$i.log 2>&1 &
done; wait
```

The two steps are independent. Rerunning the same command resumes an interrupted run.

## Evaluation (CPU)

```bash
python scripts/evaluate_online.py --split data/mevis/valid_u --sample 150 --seed 0 \
    --cache-dir cache/valid_u --output results/valid_u_150 --inject 0.33 --jobs 8
```

Variants: `judge_default` (decide once), `judge_stream` (latest judge mask, no tracks),
`overwrite` (each answer replaces the last), `same_calls` (overwrite, asking as often as
`full`), `full`, and the ablations `no_accumulation`, `no_triggers`, `no_novelty`,
`no_fallback`. Besides J&F (overall and per third of the video), the summary reports
identity accuracy, the share and time of right confirmations, switches (and wrong ones),
judge calls per frame, and recovery after an injected fault.

Tune on the tuning set with `--set FIELD=VALUE` (fields of `DecisionConfig` in
`src/rvos/online.py`), e.g. `--set judge_interval=6 evidence_rate=0.4`.

## Examples and videos (CPU)

```bash
python scripts/find_examples.py results/valid_u_150/records.jsonl --top 5
python scripts/render_online.py --split data/mevis/valid_u --video-id <id> --expression-id <n> \
    --cache-dir cache/valid_u --output videos/<id>_<n>.mp4 --truth
```

For a video of our own, extract frames (`ffmpeg -i race.mp4 -vf fps=10 data/own/race/%05d.jpg`)
and pass `--frames data/own/race --name race --sentence "..."` instead of `--split` to all
three scripts; give `--phrase` to `cache_tracks.py`.
