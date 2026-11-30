# ExpertHTR

Official code of **ExpertHTR: Structure-Aware Multitask Supervision and Pointer-Guided Fine-Grained
Experts for Page-Level Handwritten Text Recognition**.

<p align="center"><img src="docs/overview.png" alt="ExpertHTR overview" width="900"></p>

Page-level handwritten text recognition with a vision–language model (VLM). ExpertHTR combines two
parts:

- **Structure-aware multitask supervision.** The annotations of each collection are mapped to a
  Page–Region–Line representation, from which four tasks are built without new labels: Page
  Transcription, Physical Line Counting, Text-to-Line Localization and Line-Span Transcription.
- **PF-MoE (pointer-guided fine-grained Mixture-of-Experts).** In four decoder layers, a pointer
  initialised from the layer's own attention selects, for every generated token, 16 fine cells of the
  page at 8, 16 and 32 px. Four routed experts read them through a small cross-attention and add a
  gated correction to the original FFN. The number of visual tokens does not change.

<p align="center"><img src="docs/pfmoe.png" alt="One PF-MoE layer" width="800"></p>

## Results

CER (%) on the test sets of seven benchmarks (1,327 pages). One ExpertHTR checkpoint serves all
seven collections, without synthetic data. DAN-family results are those reported by Meta-DAN
(one model per dataset, synthetic pretraining); their HWDB2.0 and RIMES values are our evaluation of
the released checkpoints on the same test sets.

| Method | BRESSAY | Bentham | HWDB2.0 | IAM | READ-2016 | RIMES | ScribbleLens |
|---|---:|---:|---:|---:|---:|---:|---:|
| DAN | 2.43 | – | **0.84** | 4.23 | **3.85** | 3.72 | 4.38 |
| Faster DAN | **2.34** | – | 1.40 | 4.16 | 4.34 | 3.45 | 4.81 |
| Meta-DAN | 2.38 | – | 1.59 | 4.79 | 4.22 | **3.25** | **4.31** |
| Dense (Qwen3.5-0.8B, same data, no PF-MoE) | 11.16 | 15.40 | 2.36 | 2.99 | 22.67 | 4.02 | 22.38 |
| **ExpertHTR** (Qwen3.5-0.8B) | 8.17 | 13.49 | 2.50 | 2.96 | 14.35 | 4.05 | 15.18 |
| **ExpertHTR** (Qwen3.5-2B) | 28.96 | 4.55 | 2.92 | 3.43 | 34.22 | 3.35 | 33.56 |
| **ExpertHTR** (churro-3B) | 13.14 | **2.79** | 1.55 | **1.62** | 9.28 | 4.48 | 10.80 |

PF-MoE on each backbone, micro-averaged over all 1,327 pages:

| Backbone | Training | CER without → with PF-MoE | Pages stuck in a loop | Added parameters |
|---|---|---:|---:|---:|
| Qwen3.5-0.8B | full fine-tuning | 8.81 → **6.81** | 16 → **3** | 108.6M |
| Qwen3.5-2B | LoRA | 19.95 → **18.19** | 62 → **46** | 292.7M |
| churro-3B | LoRA | 10.55 → **8.51** | 19 → **7** | 491.9M |

## Installation

Python ≥ 3.11 and one CUDA GPU (the reported runs used one 96 GB GPU).

```bash
conda create -n experthtr python=3.13 -y && conda activate experthtr
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
pip install -e .
# optional: faster Qwen3.5 linear attention
pip install --no-deps flash-linear-attention==0.6.0 fla-core==0.6.0 einops==0.8.2
```

This installs the `experthtr` command (`python -m experthtr` works too).

## Prepare data and weights

Put everything under the repository root (or change the paths in the configs):

```
data/experthtr/page_multitask/{train,valid,test}.jsonl     # records, see below
data/experthtr/<image files>                               # paths are relative to data/experthtr
checkpoints/convnext_tiny-983f1562.pth                     # ConvNeXt-Tiny, ImageNet
checkpoints/qwen3.5-0.8b-dense/                            # backbone for qwen3.5-0.8b.yaml
checkpoints/Qwen3.5-2B/  checkpoints/qwen3.5-2b-stage1-lora/   # for qwen3.5-2b.yaml
checkpoints/churro-3B/   checkpoints/churro-3b-stage1-lora/    # for churro-3b.yaml
```

**Records.** One JSON object per line; every task of the same page is its own record:

```json
{"id": "iam_a01-000u_page",
 "images": ["IAM/a01-000u.png"],
 "messages": [{"role": "user", "content": "<image>instruction of the task"},
              {"role": "assistant", "content": "[R1]: first line\nsecond line"}],
 "metadata": {"source_dataset": "IAM", "task": "page_htr"}}
```

`task` is one of `page_htr`, `line_count`, `phrase_line_lookup`, `line_range_htr`. Metrics are reported
per `source_dataset`; the CER of `page_htr` ignores the region tags `[Rk]:`.

**Weights.**

| File | Where it comes from |
|---|---|
| `convnext_tiny-983f1562.pth` | `https://download.pytorch.org/models/convnext_tiny-983f1562.pth` |
| `qwen3.5-0.8b-dense/` | stage-1 dense multitask model of Qwen3.5-0.8B: `full_model_state.pt` (keys prefixed `base_model.`), `config.json` and the processor files |
| `Qwen3.5-2B/`, `churro-3B/` | Hugging Face `Qwen/Qwen3.5-2B` and `stanford-oval/churro-3B` |
| `*-stage1-lora/` | stage-1 LoRA adapters in PEFT format (`adapter_config.json`, `adapter_model.safetensors`) |

## Configure

All settings are in `configs/base.yaml`, with a comment on every line. The three backbone configs
extend it and change only what differs:

| Config | Backbone | Training | PF-MoE layers | Experts |
|---|---|---|---|---|
| `configs/qwen3.5-0.8b.yaml` | Qwen3.5-0.8B | full fine-tuning | 7, 11, 15, 19 | 4 × 896 |
| `configs/qwen3.5-2b.yaml` | Qwen3.5-2B | frozen + LoRA r64 | 7, 11, 15, 19 | 4 × 1536 |
| `configs/churro-3b.yaml` | churro-3B (Qwen2.5-VL) | frozen + LoRA r64 | 11, 17, 23, 29 | 4 × 2752 |

What you typically change:

| Key | Meaning |
|---|---|
| `model.checkpoint` / `model.hf_dir` / `model.adapter` | where the backbone is |
| `data.root`, `data.train`, `data.valid`, `data.test` | where the records and images are |
| `run.name`, `run.output_dir` | where the run is written |
| `train.batch_size`, `train.grad_accum` | memory vs. speed; keep their product at 32 |
| `train.gradient_checkpointing` | `true` if the GPU runs out of memory |
| `transcribe.prompt` | Page Transcription instruction, the same text as in the `page_htr` records |

Change a value for one run without editing files:

```bash
experthtr train --config configs/qwen3.5-0.8b.yaml --set run.name=try2 train.batch_size=2 train.grad_accum=16
```

## Train, evaluate, transcribe

```bash
# one epoch, then the last checkpoint is evaluated once on the test split
experthtr train --config configs/qwen3.5-0.8b.yaml

# evaluate a checkpoint again
experthtr evaluate --checkpoint runs/experthtr_qwen3.5-0.8b/checkpoints/last --split test

# transcribe page images
experthtr transcribe --checkpoint runs/experthtr_qwen3.5-0.8b/checkpoints/last --image page1.jpg page2.jpg

# paired bootstrap between two runs (B - A, 95% interval), overall and per dataset
experthtr compare runs/A/eval/test_predictions.jsonl runs/B/eval/test_predictions.jsonl
```

A run writes `runs/<run.name>/`:

| File | Content |
|---|---|
| `config.yaml`, `run_info.json` | the full config and the parameter counts |
| `history.jsonl` | loss, learning rates, expert share, gate value and stride share per layer |
| `checkpoints/last/` | weights (`full_model_state.pt`) and the config that built them |
| `eval/test_predictions.jsonl` | one row per record: prediction, reference, CER, length, loop flag |
| `eval/test_metrics.json` | CER, WER, skipped and repeated lines, overall and per dataset |

## Checkpoints of the research code

Checkpoints trained before this release use older parameter names. Convert them once:

```bash
experthtr convert --old <old run>/checkpoints/last --config configs/qwen3.5-0.8b.yaml \
                  --out checkpoints/experthtr-qwen3.5-0.8b
experthtr evaluate --checkpoint checkpoints/experthtr-qwen3.5-0.8b
```

## Code

```
configs/                 base.yaml (all settings) and one file per backbone
src/experthtr/
  cli.py                 the experthtr command
  config.py              YAML loading, `extends:` and --set overrides
  data/                  records, page resizing, chat-template batches
  models/
    cells.py             ConvNeXt cells and their local refinement
    pointer.py           attention-guided pointer
    evidence.py          evidence attention
    pfmoe.py             PF-MoE layer: router, correction gate, experts
    install.py           hooks that attach PF-MoE to the backbone
    model.py             model assembly, loss, generation
    backbone.py, lora.py, loss.py, state.py
  train/                 training loop and optimizer
  eval/                  generation, CER / WER, bootstrap
```

## Notes

- Training uses one GPU; an interrupted epoch cannot be resumed.
- In bf16, cached decoding and a full forward differ slightly, so a few pointer or router choices can
  differ between them. Compare models with the same precision and batch size.
- Datasets and base models keep their own licenses; obtain them from their providers.

## License

Apache-2.0 (see `LICENSE` and `NOTICE`).
