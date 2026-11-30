"""Command line: experthtr {train, evaluate, transcribe, compare, convert}.

    experthtr train      --config configs/qwen3.5-0.8b.yaml
    experthtr evaluate   --checkpoint runs/experthtr_qwen3.5-0.8b/checkpoints/last --split test
    experthtr transcribe --checkpoint runs/experthtr_qwen3.5-0.8b/checkpoints/last --image page.jpg
    experthtr compare    runs/A/eval/test_predictions.jsonl runs/B/eval/test_predictions.jsonl
    experthtr convert    --old <research checkpoint> --config configs/qwen3.5-0.8b.yaml --out <dir>

Every command that reads a config accepts overrides: --set section.key=value ...
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config, resolve_path, save_config


def _train(args) -> None:
    from .train import train

    train(load_config(args.config, args.set), skip_eval=args.skip_eval)


def _load(args):
    from .models import build_model

    checkpoint = resolve_path(args.checkpoint)
    cfg = load_config(checkpoint / "config.yaml", args.set)
    return cfg, build_model(cfg, weights=checkpoint, for_inference=True), checkpoint


def _evaluate(args) -> None:
    from .data import make_dataset, make_loader
    from .eval import evaluate, format_summary
    from .runtime import write_json

    cfg, bundle, checkpoint = _load(args)
    loader = make_loader(cfg, make_dataset(cfg, bundle.processor, args.split), bundle.processor,
                         cfg["eval"]["batch_size"], shuffle=False)
    output = Path(args.output) if args.output else checkpoint.parent.parent / "eval"
    metrics = evaluate(bundle, loader, cfg, output / f"{args.split}_predictions.jsonl")
    write_json(output / f"{args.split}_metrics.json", metrics)
    print(format_summary(metrics))
    print(f"Outputs: {output}")


def _transcribe(args) -> None:
    from .eval import transcribe

    cfg, bundle, _ = _load(args)
    prompt = args.prompt or cfg["transcribe"]["prompt"]
    for image in args.image:
        print(f"=== {image}\n{transcribe(bundle, cfg, Path(image), prompt)}\n")


def _compare(args) -> None:
    from .eval import paired_bootstrap
    from .runtime import read_jsonl

    result = paired_bootstrap(read_jsonl(Path(args.a)), read_jsonl(Path(args.b)), args.unit, args.samples)
    print(f"{'source':16s} {'n':>5s} {'A %':>7s} {'B %':>7s} {'B-A':>7s}   95% interval")
    for name, r in result.items():
        print(f"{name:16s} {r['n']:5d} {100 * r['a']:7.2f} {100 * r['b']:7.2f} {100 * r['diff']:+7.2f}"
              f"   [{100 * r['ci_low']:+.2f}, {100 * r['ci_high']:+.2f}]")


def _convert(args) -> None:
    import torch

    from .models import convert_legacy_state_dict
    from .models.backbone import STATE_FILE, read_state_dict

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state = convert_legacy_state_dict(read_state_dict(Path(args.old) / STATE_FILE))
    torch.save({"model_state_dict": state}, out / STATE_FILE)
    save_config(load_config(args.config), out / "config.yaml")
    print(f"Converted checkpoint written to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="experthtr", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def with_overrides(command):
        command.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config keys")
        return command

    command = with_overrides(commands.add_parser("train", help="train ExpertHTR, then test the last checkpoint"))
    command.add_argument("--config", required=True)
    command.add_argument("--skip-eval", action="store_true", help="train only")
    command.set_defaults(run=_train)

    command = with_overrides(commands.add_parser("evaluate", help="CER / WER of a checkpoint on a split"))
    command.add_argument("--checkpoint", required=True, help="directory written by `experthtr train`")
    command.add_argument("--split", choices=["valid", "test"], default="test")
    command.add_argument("--output", help="output directory (default: <run>/eval)")
    command.set_defaults(run=_evaluate)

    command = with_overrides(commands.add_parser("transcribe", help="transcribe page images"))
    command.add_argument("--checkpoint", required=True)
    command.add_argument("--image", required=True, nargs="+")
    command.add_argument("--prompt", help="instruction (default: transcribe.prompt of the config)")
    command.set_defaults(run=_transcribe)

    command = commands.add_parser("compare", help="paired bootstrap of two prediction files (B - A)")
    command.add_argument("a")
    command.add_argument("b")
    command.add_argument("--unit", choices=["cer", "wer"], default="cer")
    command.add_argument("--samples", type=int, default=10000)
    command.set_defaults(run=_compare)

    command = commands.add_parser("convert", help="rename the weights of a research-code checkpoint")
    command.add_argument("--old", required=True, help="checkpoint directory of the research code")
    command.add_argument("--config", required=True, help="config of the same backbone in configs/")
    command.add_argument("--out", required=True)
    command.set_defaults(run=_convert)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
