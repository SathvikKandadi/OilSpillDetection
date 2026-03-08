import argparse

from src.training.train import TrainConfig, run_training


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train UNet for oil spill segmentation")
    parser.add_argument(
        "--data-root",
        type=str,
        default="data/raw",
        help="Root directory containing 'images/' and 'masks/' GeoTIFF folders",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.2,
        help="Fraction of data used for validation (0.0 to disable)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/unet_oilspill.pt",
        help="Path to save model checkpoint",
    )

    args = parser.parse_args()

    cfg = TrainConfig(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        val_split=args.val_split,
        checkpoint_path=args.checkpoint,
    )
    return cfg


def main() -> None:
    cfg = parse_args()
    run_training(cfg)


if __name__ == "__main__":
    main()

