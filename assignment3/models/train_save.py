import argparse
from pathlib import Path

import torch
from torch import optim

from models_cnn import BACKBONES, MainModel, build_criteria, evaluate, train_epoch
from utkloader import SPLIT_SEED, UTK_DIR, utk_loader


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_inputs():
    parser = argparse.ArgumentParser(description="Train a multi-task UTKFace model")
    parser.add_argument("--data-dir", type=Path, default=Path(UTK_DIR))
    parser.add_argument("--test-size", type=float, default=0.35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--model-name", default="model")
    parser.add_argument("--backbone", choices=BACKBONES, default="resnet18")
    parser.add_argument("--output-dir", type=Path, default=Path("model_checkpoints"))
    return parser.parse_args()


def main(args):
    device = get_device()
    print(f"Device: {device}")

    model = MainModel(args.backbone).to(device)
    _, train_loader, _, test_loader = utk_loader(
        root_dir=str(args.data_dir),
        transf=model.preprocess,
        test_size=args.test_size,
        batch_size=args.batch_size,
    )
    criteria = build_criteria()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    train_epoch(model, args.epochs, train_loader, optimizer, criteria, device)

    checkpoint_path = args.output_dir / f"{args.model_name}.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "backbone": args.backbone,
        "pretrained": True,
        "data_dir": str(args.data_dir.resolve()),
        "split_seed": SPLIT_SEED,
        "test_size": args.test_size,
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
        },
    }
    torch.save(checkpoint, checkpoint_path)
    print(f"Saved checkpoint and split settings to {checkpoint_path}")

    metrics, _, _ = evaluate(model, test_loader, criteria, device)
    print("Holdout metrics:", metrics)


if __name__ == "__main__":
    main(parse_inputs())
