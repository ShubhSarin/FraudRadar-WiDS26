"""Week 3 Stub 4: Entrypoint for Stage 1 Pretraining, Config E (Full TGN), and Config F (Hybrid).

Usage (once implemented):
    python week-3/stubs/run_week3_configs.py --config E --dataset D1 --seed 42 --gamma 2.0
    python week-3/stubs/run_week3_configs.py --config F --dataset D4 --seed 42 --prune-ratio 0.3
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence


SUPPORTED_CONFIGS: tuple[str, ...] = ("E", "F")
SUPPORTED_DATASETS: tuple[str, ...] = ("D1", "D2", "D3", "D4")
DEFAULT_SEEDS: tuple[int, ...] = (42, 123)
SUPPORTED_GAMMAS: tuple[float, ...] = (1.0, 2.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run FraudRadar Week 3 Config E (Full TGN) or Config F (Hybrid + Defense)."
    )
    parser.add_argument("--config", choices=SUPPORTED_CONFIGS, default="E")
    parser.add_argument("--dataset", choices=SUPPORTED_DATASETS, default="D1")
    parser.add_argument("--seed", type=int, choices=DEFAULT_SEEDS, default=42)
    parser.add_argument("--pretrain-epochs", type=int, default=10)
    parser.add_argument("--finetune-epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--hard-neg-ratio", type=float, default=0.5)
    parser.add_argument("--gamma", type=float, choices=SUPPORTED_GAMMAS, default=2.0)
    parser.add_argument("--aux-link-weight", type=float, default=0.1)
    parser.add_argument("--prune-ratio", type=float, default=0.3)
    parser.add_argument(
        "--pretrained-ckpt",
        type=Path,
        default=None,
        help="Optional existing Stage 1 checkpoint to reuse across Config E and F.",
    )
    parser.add_argument("--drive-dir", type=Path, default=Path("artifacts/week3"))
    parser.add_argument("--deterministic", action="store_true")
    return parser


def run_stage1_pretraining(
    dataset: str,
    seed: int,
    *,
    pretrain_epochs: int = 10,
    batch_size: int = 200,
    hard_neg_ratio: float = 0.5,
    drive_dir: Path = Path("artifacts/week3"),
) -> Path:
    """Pretrain TGNMemory + TransformerConv on train_data link prediction with hard negatives.

    Returns:
        Path to the saved Stage 1 pretrained checkpoint on Drive/local disk.
    """
    raise NotImplementedError(
        "Implement Stage 1 self-supervised link-prediction pretraining on train_data only."
    )


def run_config_e_full_tgn(
    dataset: str,
    seed: int,
    *,
    pretrained_ckpt: Path,
    finetune_epochs: int = 25,
    patience: int = 5,
    batch_size: int = 200,
    gamma: float = 2.0,
    aux_link_weight: float = 0.1,
    drive_dir: Path = Path("artifacts/week3"),
    deterministic: bool = False,
) -> dict[str, object]:
    """Fine-tune Config E (Full TGN) with Focal Loss + time-decay features on val_data only."""
    raise NotImplementedError(
        "Implement Config E Stage 2 fine-tuning (never touch the locked 15% test split)."
    )


def run_config_f_hybrid_defense(
    dataset: str,
    seed: int,
    *,
    pretrained_ckpt: Path,
    finetune_epochs: int = 25,
    patience: int = 5,
    batch_size: int = 200,
    gamma: float = 2.0,
    aux_link_weight: float = 0.1,
    prune_ratio: float = 0.3,
    drive_dir: Path = Path("artifacts/week3"),
    deterministic: bool = False,
) -> dict[str, object]:
    """Fine-tune Config F (Hybrid TGN + Neighbor Pruning + Memory Drift) on val_data only."""
    raise NotImplementedError(
        "Implement Config F Hybrid TGN + Defense (never touch the locked 15% test split)."
    )


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.pretrained_ckpt is not None:
        ckpt = args.pretrained_ckpt
    else:
        ckpt = run_stage1_pretraining(
            args.dataset,
            args.seed,
            pretrain_epochs=args.pretrain_epochs,
            batch_size=args.batch_size,
            hard_neg_ratio=args.hard_neg_ratio,
            drive_dir=args.drive_dir,
        )
    if args.config == "E":
        run_config_e_full_tgn(
            args.dataset,
            args.seed,
            pretrained_ckpt=ckpt,
            finetune_epochs=args.finetune_epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            gamma=args.gamma,
            aux_link_weight=args.aux_link_weight,
            drive_dir=args.drive_dir,
            deterministic=args.deterministic,
        )
    else:
        run_config_f_hybrid_defense(
            args.dataset,
            args.seed,
            pretrained_ckpt=ckpt,
            finetune_epochs=args.finetune_epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            gamma=args.gamma,
            aux_link_weight=args.aux_link_weight,
            prune_ratio=args.prune_ratio,
            drive_dir=args.drive_dir,
            deterministic=args.deterministic,
        )


if __name__ == "__main__":
    main()
