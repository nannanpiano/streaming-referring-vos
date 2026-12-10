# 在线系统：运行手册

中文 | [English](online_en.md)

这份手册说明怎样在有 GPU 的机器上跑在线系统，从检查模型、缓存结果，到评测、挑例子、渲染展示视频。

## 系统在做什么

每一帧：

1. **SAM 3 跟住所有同类物体**，每个物体一条带编号的轨迹（`rvos.streaming`）。
2. **裁判判断"句子说的是谁"**：Sa2VA 是专门训练过指代分割的模型，每次给它看从第 0 帧到当前帧之间挑出的 5 帧（近处密、远处疏），它输出当前帧的掩码（`rvos.sa2va_judge`）。
3. **决策层**（`rvos.online`）把裁判的掩码按覆盖比例变成对各条轨迹的投票，累积成证据，再由状态机决定：
   - **未确认 / 暂定 / 确认**：确认之前输出当前领先者；
   - **换人（纠错）**：已确认的目标只有在别的轨迹连续两次、并且看到新画面的判断里都领先时才被替换；
   - **暂不可见**：目标被遮挡时保留身份，不换人；长时间不见才算丢失，丢失后允许立即换；
   - **事件触发**：新轨迹出现、目标消失或回来、目标面积突变、证据和目标不一致时，提前再问一次裁判；
   - **裁判掩码兜底**：裁判连续两次指向所有轨迹之外的区域（SAM 3 漏检了目标）时，直接输出裁判的掩码。

Sa2VA 的默认用法是只看前 5 帧判断一次，之后一直传播，永远不改。这就是我们要比较的"只判一次"基线。

## 为什么分成"缓存"和"决策"两步

只有 SAM 3 和 Sa2VA 需要 GPU，而且它们可能需要不同的软件版本。所以先各跑一遍，把结果存下来：

| 步骤 | 脚本 | 需要 | 产出 |
|---|---|---|---|
| 1 | `scripts/cache_tracks.py` | GPU，SAM 3 环境 | 每段视频每一帧的所有轨迹 |
| 2 | `scripts/cache_judge.py` | GPU，Sa2VA 环境 | 每个时刻 t 裁判只用 0..t 帧给出的掩码；以及默认用法的结果 |
| 3 | `scripts/evaluate_online.py` | 只要 CPU | 所有对比组和消融的分数、在线指标 |
| 4 | `scripts/find_examples.py`、`scripts/render_online.py` | 只要 CPU | 展示用的例子和三栏视频 |

缓存不违反在线约束：轨迹缓存里第 t 帧的结果是 SAM 3 只看了 0..t 帧得到的；裁判的每个回答都记录了它看过哪些帧，全部不晚于它所针对的那一帧，读取时会检查。

好处是：第 1、2 步每组数据只跑一次；之后所有消融、调参、错误注入都在 CPU 上几秒到几分钟跑完，不再占 GPU。

## 环境

### SAM 3 环境（第 1 步）

和原来一样：

```bash
bash scripts/setup_env.sh
conda activate rvos
```

A100 的驱动通常较新，可以装 CUDA 12.6 的 PyTorch：

```bash
TORCH_INDEX=https://download.pytorch.org/whl/cu126 bash scripts/setup_env.sh
```

权重：SAM 3 用 `bash scripts/download_weights.sh`；第 0 帧给 SAM 3 提短语用的 Qwen2.5-VL-7B 见 [setup.md](setup.md)。

### Sa2VA 环境（第 2 步）

**以下步骤按 Sa2VA 模型卡和代码整理，还没有在我们的机器上验证过**，第一次装请留意报错。

```bash
conda create -n sa2va python=3.11 -y
conda activate sa2va
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install "transformers>=4.57,<5" accelerate qwen-vl-utils timm pycocotools opencv-python-headless scikit-image pillow numpy
pip install -e . --no-deps
```

下载模型（约 21 GB；连不上 Hugging Face 时设 `HF_ENDPOINT=https://hf-mirror.com`）：

```bash
huggingface-cli download ByteDance/Sa2VA-Qwen3-VL-4B-SAM3 --local-dir checkpoints/Sa2VA-Qwen3-VL-4B-SAM3
```

如果版本冲突，Sa2VA 官方仓库（github.com/bytedance/Sa2VA）给的是 `uv sync --extra=latest`，可以按它的依赖版本来装。

## 第一天：先检查裁判（约 10–20 分钟）

```bash
conda activate sa2va
python scripts/check_judge.py --split data/mevis/valid_u --sample 10 --seed 1 \
    --model checkpoints/Sa2VA-Qwen3-VL-4B-SAM3 --output results/check_judge
```

它会对 10 句话分别跑默认用法和"只看过去帧"的用法，打印每句的 J&F、每次调用的秒数、显存峰值，并在 `results/check_judge/` 里存下最后一帧的对比图（橙色是默认用法，青色是只看过去帧）。

判读：

| 看什么 | 希望看到 | 如果不是 |
|---|---|---|
| 能不能跑完 | 不报错 | 把完整报错和 `pip list \| grep -E "torch\|transformers"` 发到群里 |
| `mean_default_j_and_f` | 明显高于 0.57（我们旧系统的水平） | 换别的 Sa2VA 权重，或退回旧的 Qwen 裁判 |
| `mean_causal_j_and_f` | 不比默认用法差太多 | 说明只看过去帧时裁判不可靠，要调挑帧方式 |
| `mean_seconds_per_causal_call` | 1 秒左右或更少 | 缓存时把 `--every` 调大 |

## 缓存

用两组不重叠的句子：**调参集**（随机 50 句，种子 1）用来定门槛，**报告集**（随机 150 句，种子 0，和旧系统的参照基线同一批）用来出最终数字。两个集合都按下面的方式缓存，只是把 `--sample 150 --seed 0` 换成 `--sample 50 --seed 1`，`--cache-dir` 也可以共用。

第 1 步，轨迹（SAM 3 环境，4 张卡并行）：

```bash
conda activate rvos
for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$i python scripts/cache_tracks.py \
        --split data/mevis/valid_u --sample 150 --seed 0 \
        --cache-dir cache/valid_u --shard $i/4 > logs/tracks_$i.log 2>&1 &
done; wait
```

第 2 步，裁判（Sa2VA 环境，4 张卡并行）：

```bash
conda activate sa2va
for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$i python scripts/cache_judge.py \
        --split data/mevis/valid_u --sample 150 --seed 0 \
        --cache-dir cache/valid_u --mode both --shard $i/4 > logs/judge_$i.log 2>&1 &
done; wait
```

- 两步互不依赖，可以同时在不同的卡上跑。
- 中断后用同一条命令重跑即可，已经存好的文件会跳过。
- 耗时估计：150 句约 9,500 帧。SAM 3 在 L40 上约 0.3 秒/帧；裁判默认每 2 帧问一次（`--every 2`），每次耗时以第一天检查的结果为准。
- 第 0 帧给 SAM 3 的短语由 Qwen2.5-VL 提出（`--vlm`）。想沿用旧实验的短语，可以加 `--phrases-from <旧的 scores.json>`。

## 评测（只用 CPU）

```bash
python scripts/evaluate_online.py --split data/mevis/valid_u --sample 150 --seed 0 \
    --cache-dir cache/valid_u --output results/valid_u_150 --inject 0.33 --jobs 8
```

结果在 `results/valid_u_150/`：`summary.md`（表格）、`summary.json`、`records.jsonl`（每句的详细结果）。

对比组：

| 名称 | 含义 |
|---|---|
| `judge_default` | Sa2VA 默认用法：只判一次 |
| `judge_stream` | 每帧直接用裁判最近一次的掩码，不用轨迹 |
| `overwrite` | 轨迹 + 裁判，新回答直接覆盖旧回答 |
| `same_calls` | 同上，但提问次数和 `full` 相同（检验提升是否只因为问得多） |
| `full` | 完整系统 |
| `no_accumulation`、`no_triggers`、`no_novelty`、`no_fallback` | 分别去掉：证据累积、事件触发、新画面加权、裁判掩码兜底 |

表格里的指标：

| 指标 | 含义 |
|---|---|
| J&F，以及前 / 中 / 后三段 | MeViS 标准分数；分段能看出"逐步确认"的效果（只判一次的方法后段会差） |
| identity acc. | 选中的轨迹恰好等于"事后最吻合轨迹"的帧占比 |
| confirmed right、confirm time | 最终确认到正确目标的比例，以及确认发生在视频的什么位置 |
| switches (wrong) | 确认后换人的次数（其中换错的次数） |
| calls/frame | 每帧平均问裁判几次 |
| fault recovered、recovery frames | 错误注入（在 1/3 处把目标强制换错）后换回正确目标的比例和所用帧数 |

注意：J&F 按"看完整段视频后的答案"从第 0 帧算起，会惩罚"逐步确认"，只作参考；评判主要看分段 J&F 和在线指标。

调参只在调参集上做，用 `--set` 直接改状态机的参数，不用改代码，例如：

```bash
python scripts/evaluate_online.py --split data/mevis/valid_u --sample 50 --seed 1 \
    --cache-dir cache/valid_u --output results/tune_interval6 --variants full \
    --set judge_interval=6 evidence_rate=0.4
```

可调的参数和默认值见 `src/rvos/online.py` 的 `DecisionConfig`。

## 挑例子和渲染展示视频（只用 CPU）

```bash
python scripts/find_examples.py results/valid_u_150/records.jsonl --top 5
```

它会列出几类候选：中途纠正到正确目标的、等了一段时间才确认的、遮挡后仍保持的、错误注入后恢复的、以及失败的，每行给出渲染用的参数。然后：

```bash
python scripts/render_online.py --split data/mevis/valid_u --video-id <id> --expression-id <n> \
    --cache-dir cache/valid_u --output videos/<id>_<n>.mp4 --truth
```

画面分三栏：左边是 Sa2VA 默认用法，中间是我们的系统（所有轨迹描边编号，当前目标填色），右边是状态、每条轨迹的证据条和事件记录。`--truth` 会用白线画出标准答案；`--inject 0.4` 会在 40% 处注入错误，展示纠错。

## 自己拍的视频

先把视频拆成帧（例如每秒 10 帧）：

```bash
mkdir -p data/own/race && ffmpeg -i race.mp4 -vf fps=10 data/own/race/%05d.jpg
```

然后用 `--frames`、`--name`、`--sentence` 代替 `--split`，三个脚本都支持：

```bash
python scripts/cache_tracks.py --frames data/own/race --name race \
    --sentence "the person who ends up running fastest" --phrase person --cache-dir cache/own
python scripts/cache_judge.py --frames data/own/race --name race \
    --sentence "the person who ends up running fastest" --cache-dir cache/own
python scripts/render_online.py --frames data/own/race --name race \
    --sentence "the person who ends up running fastest" --cache-dir cache/own --output videos/race.mp4
```

`--phrase` 是给 SAM 3 的类别名词，自己的视频建议直接指定。

## 常见问题

- **Sa2VA 加载报错**：多半是 transformers 版本或缺包（`qwen-vl-utils`、`timm`）。把完整报错发出来。
- **"Sa2VA returned masks of shape …"**：同一段视频的帧尺寸不一致，或者模型返回格式和预期不同。把报错发出来。
- **默认用法显存不够**：长视频一次传入所有帧。可以先只跑 `--mode causal`，默认用法挑短视频跑。
- **某句评测显示 missing**：对应的缓存文件还没生成，看第 1、2 步的日志。
- **想确认没有用到未来帧**：裁判缓存里每个回答都存了它看过的帧号（`context`），`CachedJudge` 读取时会检查不晚于该回答所针对的帧。

## 代码在哪里

| 文件 | 内容 |
|---|---|
| `src/rvos/online.py` | 挑帧、投票、证据、状态机、对比组设置 |
| `src/rvos/online_metrics.py` | 在线指标 |
| `src/rvos/sa2va_judge.py` | Sa2VA 封装 |
| `src/rvos/caches.py` | 缓存的读写 |
| `src/rvos/archive.py`、`src/rvos/camera.py` | 轨迹档案和镜头运动估计（运动、位置记忆） |
| `tests/test_online.py`、`tests/test_online_pipeline.py` | 决策层的单元测试和端到端测试（不需要 GPU） |
