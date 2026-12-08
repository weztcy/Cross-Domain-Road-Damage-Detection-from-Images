"""Standard CLI entrypoint for Cross-Domain Road Damage Detection pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cross-Domain Road Damage Detection CLI (TorchVision Faster R-CNN)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # audit
    p_audit = sub.add_parser("audit", help="Audit raw RDD2022 datasets and manifests")
    p_audit.add_argument("--config", required=True, help="Path to YAML config (e.g. configs/project.yaml)")

    # prepare
    p_prep = sub.add_parser("prepare", help="Create deterministic group-aware splits and prepared JSONL")
    p_prep.add_argument("--config", required=True, help="Path to YAML config")

    # train
    p_train = sub.add_parser("train", help="Run smoke test or full training")
    p_train.add_argument("--config", required=True, help="Path to YAML config")
    p_train.add_argument("--experiment", required=True, choices=["baseline", "variant"], help="Experiment name")
    p_train.add_argument("--run-id", required=True, help="Unique run identifier")
    p_train.add_argument("--smoke-test", action="store_true", help="Run minimal pipeline verification smoke test")
    p_train.add_argument("--resume", action="store_true", help="Resume from last.pt if compatible")

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Evaluate validation runs or frozen holdout protocol")
    p_eval.add_argument("--config", default="configs/project.yaml", help="Path to YAML config")
    p_eval.add_argument("--phase", required=True, choices=["validation", "holdout"], help="Evaluation phase")
    p_eval.add_argument("--runs", nargs="+", help="Run IDs to evaluate in validation phase")
    p_eval.add_argument("--protocol", help="Path to frozen protocol.json for holdout phase")

    # predict
    p_pred = sub.add_parser("predict", help="Run inference on an image or folder using frozen protocol")
    p_pred.add_argument("--config", default="configs/project.yaml", help="Path to YAML config")
    p_pred.add_argument("--protocol", required=True, help="Path to frozen protocol.json")
    p_pred.add_argument("--input", required=True, help="Path to image or directory")
    p_pred.add_argument("--output", required=True, help="Directory to write JSON and overlays")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.command == "audit":
        from src.audit import run_audit

        run_audit(cfg)
    elif args.command == "prepare":
        from src.prepare import run_prepare

        run_prepare(cfg)
    elif args.command == "train":
        from src.train import run_train

        run_train(
            cfg,
            experiment=args.experiment,
            run_id=args.run_id,
            smoke_test=args.smoke_test,
            resume=args.resume,
        )
    elif args.command == "evaluate":
        from src.evaluate import run_evaluate_holdout, run_evaluate_validation

        if args.phase == "validation":
            if not args.runs:
                parser.error("--runs is required for --phase validation")
            run_evaluate_validation(cfg, args.runs)
        else:
            if not args.protocol:
                parser.error("--protocol is required for --phase holdout")
            run_evaluate_holdout(cfg, args.protocol)
    elif args.command == "predict":
        from src.predict import run_predict

        run_predict(cfg, args.protocol, args.input, args.output)


if __name__ == "__main__":
    main()
