"""Single-GPU training with token-normalised gradient accumulation.

After the last epoch the last checkpoint is saved and evaluated once on `train.final_eval`.
There is no per-epoch evaluation and no checkpoint selection.
"""

from __future__ import annotations

import math
import shutil
import time
from pathlib import Path
from typing import Any, Dict

import torch
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

from ..config import resolve_path, save_config
from ..data import make_dataset, make_loader, to_device
from ..eval import evaluate, format_summary
from ..models import build_model
from ..models.backbone import STATE_FILE
from ..runtime import append_jsonl, autocast, get_logger, set_seed, write_json
from ..tracking import start_tracking
from .optim import build_optimizer

LOGGER = get_logger()


def save_checkpoint(model, cfg: Dict[str, Any], directory: Path, metadata: Dict[str, Any]) -> None:
    """Weights + the exact config that built the model, written atomically."""
    temporary = directory.parent / f".{directory.name}.tmp"
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir(parents=True)
    torch.save({"model_state_dict": model.state_dict()}, temporary / STATE_FILE)
    save_config(cfg, temporary / "config.yaml")
    write_json(temporary / "metadata.json", metadata)
    shutil.rmtree(directory, ignore_errors=True)
    temporary.rename(directory)


def train(cfg: Dict[str, Any], skip_eval: bool = False) -> None:
    run_dir = resolve_path(cfg["run"]["output_dir"]) / cfg["run"]["name"]
    if (run_dir / "history.jsonl").exists():
        raise FileExistsError(f"{run_dir} already holds a run; choose another run.name")
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")

    options = cfg["train"]
    set_seed(int(cfg["run"]["seed"]))
    bundle = build_model(cfg)
    model, device, state = bundle.model, bundle.device, bundle.model.pfmoe_state
    if options["gradient_checkpointing"]:
        model.base_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False, "context_fn": state.checkpoint_contexts})

    train_loader = make_loader(cfg, make_dataset(cfg, bundle.processor, "train"), bundle.processor,
                               options["batch_size"], shuffle=True)
    accumulation = int(options["grad_accum"])
    updates_per_epoch = math.ceil(len(train_loader) / accumulation)
    optimizer, master = build_optimizer(model, cfg)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(options["warmup_steps"]),
                                                updates_per_epoch * int(options["scheduler_epochs"]))
    balance_warmup = math.ceil(updates_per_epoch * float(cfg["loss"]["load_balance_warmup"]))
    info = {"records": len(train_loader.dataset), "updates_per_epoch": updates_per_epoch,
            "parameters": sum(p.numel() for p in model.parameters()), "new_parameters": bundle.new_parameters}
    write_json(run_dir / "run_info.json", info)
    LOGGER.info("Run %s: %s", cfg["run"]["name"], info)
    tracker = start_tracking(cfg)

    step = 0
    for epoch in range(1, int(options["epochs"]) + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        window = {"loss": 0.0, "norm": 0.0, "balance": 0.0, "batches": 0}
        micro, micro_norm, started = 0, 0.0, time.perf_counter()
        for batch_index, batch in enumerate(tqdm(train_loader, desc=f"epoch {epoch}"), start=1):
            if micro == 0:      # the last update of an epoch may have fewer micro-batches
                target = min(accumulation, len(train_loader) - batch_index + 1)
            state.load_balance_scale = min(1.0, step / balance_warmup) if balance_warmup else 1.0
            with autocast(device, bundle.dtype):
                outputs = model(**to_device(batch, device))
            outputs["loss_sum"].backward()
            micro += 1
            micro_norm += float(outputs["normalizer"])
            window["loss"] += float(outputs["lm_loss_sum"])
            window["norm"] += float(outputs["normalizer"])
            window["balance"] += float(outputs["balance_loss"])
            window["batches"] += 1
            if micro < target:
                continue

            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(micro_norm)
            clipped = model.parameters()
            if master is not None:
                master.collect_gradients()
                clipped = [p for group in optimizer.param_groups for p in group["params"]]
            grad_norm = float(torch.nn.utils.clip_grad_norm_(clipped, float(options["grad_clip"])))
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            if master is not None:
                master.copy_to_model()
                model.zero_grad(set_to_none=True)
            step += 1
            micro, micro_norm = 0, 0.0

            if step % int(options["log_every"]) == 0 or batch_index == len(train_loader):
                row = {"epoch": epoch, "step": step, "loss": window["loss"] / max(window["norm"], 1.0),
                       "balance_loss": window["balance"] / max(window["batches"], 1), "grad_norm": grad_norm,
                       "lr_backbone": optimizer.param_groups[0]["lr"], "lr_new": optimizer.param_groups[1]["lr"],
                       "seconds_per_step": (time.perf_counter() - started) / max(window["batches"] / accumulation, 1),
                       **state.pop_statistics()}
                append_jsonl(run_dir / "history.jsonl", row)
                tracker.log(row, step, "train/")
                LOGGER.info("epoch %d step %d | loss %.4f | %.2f s/step", epoch, step, row["loss"],
                            row["seconds_per_step"])
                window = {"loss": 0.0, "norm": 0.0, "balance": 0.0, "batches": 0}
                started = time.perf_counter()

        save_checkpoint(model, cfg, run_dir / "checkpoints" / "last", {"epoch": epoch, "step": step})

    split = options["final_eval"]
    if not skip_eval and split != "none":
        del optimizer, scheduler, master
        torch.cuda.empty_cache()
        state.reset()
        loader = make_loader(cfg, make_dataset(cfg, bundle.processor, split), bundle.processor,
                             cfg["eval"]["batch_size"], shuffle=False)
        metrics = evaluate(bundle, loader, cfg, run_dir / "eval" / f"{split}_predictions.jsonl")
        write_json(run_dir / "eval" / f"{split}_metrics.json", metrics)
        tracker.log(metrics, step, f"{split}/")
        LOGGER.info("%s, last checkpoint\n%s", split, format_summary(metrics))
    tracker.finish()
    LOGGER.info("Done: %s", run_dir)
