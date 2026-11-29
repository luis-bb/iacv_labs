import argparse
from pathlib import Path

import torch
from sklearn.metrics import classification_report

from models_cnn import AGE_CLASS_COUNT, BACKBONES, MainModel, build_criteria, evaluate
from utkloader import UTK_DIR, utk_loader


AGE_CLASS_NAMES = [f"{start}-{start + 9}" for start in range(0, AGE_CLASS_COUNT * 10, 10)]
GENDER_NAMES = ["male", "female"]
RACE_NAMES = ["white", "black", "asian", "indian", "other"]


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def print_report(title, actual, predicted, names):
    print(f"\n{title}")
    print(classification_report(
        actual.numpy(), predicted.numpy(), labels=list(range(len(names))),
        target_names=names, zero_division=0,
    ))


def parse_inputs():
    parser = argparse.ArgumentParser(description="Evaluate a saved UTKFace model")
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).resolve().parent.parent / "05_webcam/checkpoints/resnet18_lr3e4.pt")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--backbone", choices=BACKBONES)
    parser.add_argument("--test-size", type=float, default=0.35,
                        help="Legacy checkpoints only; new checkpoints use their saved test size.")
    return parser.parse_args()


def main(args):
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)

    device = get_device()
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    is_bundle = isinstance(checkpoint, dict) and "model_state_dict" in checkpoint

    if is_bundle:
        backbone = checkpoint["backbone"]
        data_dir = args.data_dir or Path(checkpoint["data_dir"])
        test_size = checkpoint["test_size"]
        split_seed = checkpoint["split_seed"]
    else:
        backbone = args.backbone or "resnet18"
        data_dir = args.data_dir or Path(UTK_DIR)
        test_size = args.test_size
        split_seed = 42
        print("WARNING: legacy weights contain no split manifest; evaluating a reconstructed split, "
              "which cannot be verified as the original training holdout.")

    if args.backbone and args.backbone != backbone:
        raise ValueError(f"Checkpoint uses {backbone}; --backbone={args.backbone} does not match.")

    model = MainModel(backbone, pretrained=False).to(device)
    state_dict = checkpoint["model_state_dict"] if is_bundle else checkpoint
    model.load_state_dict(state_dict)

    _, _, _, test_loader = utk_loader(
        root_dir=str(data_dir), transf=model.preprocess, test_size=test_size,
        batch_size=args.batch_size, split_seed=split_seed,
    )
    criteria = build_criteria()
    metrics, actual, predicted = evaluate(model, test_loader, criteria, device)

    print(f"\nCheckpoint: {args.checkpoint}")
    print(f"Backbone: {backbone}")
    print(f"Device: {device}")
    print("\nOverall metrics")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print_report("Age decade classification report", actual["age_class"],
                 predicted["age_class"], AGE_CLASS_NAMES)
    print_report("Gender classification report", actual["gender"],
                 predicted["gender"], GENDER_NAMES)
    print_report("Race classification report", actual["race"],
                 predicted["race"], RACE_NAMES)


if __name__ == "__main__":
    main(parse_inputs())
