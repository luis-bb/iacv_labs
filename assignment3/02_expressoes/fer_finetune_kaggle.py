#!/usr/bin/env python3
"""Fine-tune DINOv2-small on AffectNetCustom images attached to a Kaggle Notebook.

- Fine-tunes the classification head and last N transformer blocks (not just cached CLS features).
- Uses ONLY AffectNet train for fitting and internal stratified development selection.
- Held-out AffectNet val/test and independent BTFER7 are evaluated ONCE after selection.
- Never downloads the image datasets to the user's computer. Exports a portable model.

The Kaggle 'AffectNetCustom' numeric directories observed in this project correspond
visually to FER2013 order: 0 angry, 1 disgust, 2 fear, 3 happy, 4 sad, 5 surprise,
6 neutral. Verify this against the publisher's metadata before formal reporting.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import sys
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset

CLASSES = ("neutral", "happy", "sad", "surprise", "fear", "disgust", "angry")
NAME_TO_CANONICAL = {name: index for index, name in enumerate(CLASSES)}
NAME_TO_CANONICAL.update({"anger": 6, "happiness": 1, "sadness": 2,
                          "surprised": 3, "fearful": 4, "disgusted": 5})
# Kaggle's numeric folders, determined from the user's example grid.
FER2013_NUMERIC_TO_CANONICAL = (6, 5, 4, 1, 2, 3, 0)
# Original AffectNet numbering; a user-selectable alternative ONLY when verified.
ORIGINAL_NUMERIC_TO_CANONICAL = (0, 1, 2, 3, 4, 5, 6)
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BASE_MODEL = "facebook/dinov2-small"


def canonical_numeric(folder: str, affectnet_order: str) -> int | None:
    if not folder.isdigit() or not (0 <= int(folder) <= 6):
        return None
    mapping = (FER2013_NUMERIC_TO_CANONICAL if affectnet_order == "fer2013"
               else ORIGINAL_NUMERIC_TO_CANONICAL)
    return mapping[int(folder)]


def scan_labeled_folders(folder: Path, numeric: bool = False,
                         affectnet_order: str = "fer2013") -> list[tuple[Path, int]]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Pasta inexistente: {folder}")
    found = []
    for sub in sorted(folder.iterdir()):
        if not sub.is_dir():
            continue
        label = (canonical_numeric(sub.name, affectnet_order) if numeric
                 else NAME_TO_CANONICAL.get(sub.name.lower().strip().replace(" ", "")))
        if label is None:
            continue
        found.extend((p, label) for p in sorted(sub.rglob("*"))
                     if p.is_file() and p.suffix.lower() in IMAGE_EXT)
    if not found:
        raise ValueError(f"Não foram encontradas imagens anotadas em {folder}")
    return found


def balanced_limit(items: list[tuple[Path, int]], limit: int, seed: int):
    if limit <= 0 or len(items) <= limit:
        return items
    groups = defaultdict(list)
    for pair in items:
        groups[pair[1]].append(pair)
    if limit < len(groups):
        raise ValueError("Limite inferior ao número de classes disponíveis")
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    selected = []
    counter = 0
    while len(selected) < limit:
        advanced = False
        for key in sorted(groups):
            if counter < len(groups[key]):
                selected.append(groups[key][counter])
                advanced = True
                if len(selected) == limit:
                    break
        if not advanced:
            break
        counter += 1
    return selected


def split_records(affect_root, btfer_root, train_limit, eval_limit, cross_limit,
                  order, seed):
    ar = Path(affect_root)
    br = Path(btfer_root)
    if not (ar / "train").is_dir() and (ar / "AffectNetCustom" / "train").is_dir():
        ar /= "AffectNetCustom"
    if not any((br / x).is_dir() for x in ("Angry", "Happy", "Neutral")) and (br / "Batch_Ready 7").is_dir():
        br /= "Batch_Ready 7"
    eval_folder = next((name for name in ("val", "validation", "test") if (ar / name).is_dir()), None)
    if eval_folder is None:
        raise FileNotFoundError(f"AffectNet sem pasta val/validation/test em {ar}")
    train = balanced_limit(scan_labeled_folders(ar / "train", True, order), train_limit, seed)
    heldout = balanced_limit(scan_labeled_folders(ar / eval_folder, True, order), eval_limit, seed)
    cross = balanced_limit(scan_labeled_folders(br), cross_limit, seed)
    if ({str(p) for p, _ in train} & {str(p) for p, _ in heldout}):
        raise ValueError("AffectNet train e val/test partilham caminhos!")
    if {str(p) for p, _ in train} & {str(p) for p, _ in cross}:
        raise ValueError("Treino AffectNet e BTFER partilham caminhos!")
    for title, items in (("train", train), ("affectnet_eval", heldout), ("btfer_cross", cross)):
        counts = Counter(label for _, label in items)
        print(f"{title}: {len(items):,} imagens "
              f"{dict((CLASSES[i], counts[i]) for i in range(7))}", flush=True)
        if len(counts) != 7:
            raise ValueError(f"{title} contém apenas {len(counts)} classes, eram esperadas 7")
    return {"train": train, "affectnet_eval": heldout, "btfer_cross": cross}, eval_folder


def records_digest(items):
    h = hashlib.sha256()
    for p, y in items:
        stat = p.stat()
        h.update(f"{p}|{y}|{stat.st_size}\n".encode("utf-8"))
    return h.hexdigest()[:20]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Faces(Dataset):
    def __init__(self, examples, augment=False):
        self.examples = list(examples)
        self.augment = augment

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        path, label = self.examples[i]
        try:
            with Image.open(path) as raw:
                image = ImageOps.exif_transpose(raw).convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"Erro ao ler a imagem {path}") from exc
        if self.augment:
            if random.random() < 0.5:
                image = ImageOps.mirror(image)
            if random.random() < 0.55:
                image = ImageEnhance.Brightness(image).enhance(random.uniform(0.90, 1.10))
            if random.random() < 0.55:
                image = ImageEnhance.Contrast(image).enhance(random.uniform(0.90, 1.10))
        return image, int(label), str(path)


class FaceCollator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, batch):
        images, labels, paths = zip(*batch)
        pixels = self.processor(images=list(images), return_tensors="pt")["pixel_values"]
        return pixels, torch.tensor(labels, dtype=torch.long), list(paths)


class ExpressionHead(nn.Module):
    def __init__(self, embedding_dim, hidden=256, dropout=0.25):
        super().__init__()
        self.layers = nn.Sequential(nn.LayerNorm(embedding_dim),
                                    nn.Linear(embedding_dim, hidden), nn.GELU(),
                                    nn.Dropout(dropout), nn.Linear(hidden, 7))

    def forward(self, cls_token):
        return self.layers(cls_token)


def create_trainable_model(model_id, last_blocks, head_hidden=256, dropout=0.25):
    from transformers import AutoModel
    encoder = AutoModel.from_pretrained(model_id)
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    layers = getattr(getattr(encoder, "encoder", None), "layer", None)
    if layers is None:
        raise RuntimeError("Não foi possível encontrar encoder.layer na arquitetura DINOv2.")
    if not 1 <= last_blocks <= len(layers):
        raise ValueError(f"last_blocks deve estar entre 1 e {len(layers)}")
    for block in layers[-last_blocks:]:
        for parameter in block.parameters():
            parameter.requires_grad_(True)
    # Layer norm after the transformer output (if present).
    final_norm = getattr(encoder, "layernorm", None)
    if isinstance(final_norm, nn.Module):
        for parameter in final_norm.parameters():
            parameter.requires_grad_(True)
    head = ExpressionHead(int(encoder.config.hidden_size), head_hidden, dropout)
    return encoder, head


def evaluate_predictions(encoder, head, loader, device, use_amp):
    encoder.eval()
    head.eval()
    ys, preds, probabilities, paths = [], [], [], []
    with torch.inference_mode():
        for pixels, labels, batch_paths in loader:
            pixels = pixels.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                cls = encoder(pixel_values=pixels).last_hidden_state[:, 0, :]
                logits = head(cls)
            probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
            ys.extend(labels.numpy().tolist())
            preds.extend(probs.argmax(axis=1).tolist())
            probabilities.extend(probs.tolist())
            paths.extend(batch_paths)
    if not ys:
        raise ValueError("Avaliação sem imagens")
    y = np.asarray(ys, dtype=np.int64)
    predicted = np.asarray(preds, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float32)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predicted, labels=list(range(7)), average="macro", zero_division=0)
    metrics = {"accuracy": float(accuracy_score(y, predicted)),
               "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
               "macro_precision": float(precision), "macro_recall": float(recall),
               "macro_f1": float(f1), "n_images": len(y)}
    return metrics, y, predicted, p, paths


def save_evaluation(output, name, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics, y, preds, probs, paths = results
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    cm = confusion_matrix(y, preds, labels=list(range(7)))
    with (out / f"{name}_predictions.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["path", "true", "predicted", "confidence", "top3"])
        for path, target, predicted, prob in zip(paths, y, preds, probs):
            order = np.argsort(prob)[-3:][::-1]
            writer.writerow([path, CLASSES[int(target)], CLASSES[int(predicted)],
                             f"{float(prob[int(predicted)]):.5f}",
                             ";".join(f"{CLASSES[int(k)]}:{float(prob[k]):.4f}" for k in order)])
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_xticks(range(7), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(7), CLASSES)
    ax.set_xlabel("Predicted expression")
    ax.set_ylabel("Annotated expression")
    ax.set_title(f"{name}: accuracy {metrics['accuracy']:.1%} | macro-F1 {metrics['macro_f1']:.1%}")
    threshold = cm.max() / 2 if cm.size else 0
    for i in range(7):
        for j in range(7):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center",
                    fontsize=8, color="white" if cm[i, j] > threshold else "black")
    fig.tight_layout()
    fig.savefig(out / f"{name}_confusion.png", dpi=140)
    plt.close(fig)
    return metrics


def atomic_torch_save(obj, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def checkpoint_state(epoch, encoder, head, optimizer, scaler, best_f1,
                     best_epoch, patience_counter, signature, history):
    return {"epoch": epoch, "encoder": encoder.state_dict(), "head": head.state_dict(),
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "best_f1": float(best_f1), "best_epoch": best_epoch,
            "patience_counter": patience_counter, "signature": signature,
            "history": history}


def train_epoch(encoder, head, loader, optimizer, scaler, loss_fn, device, use_amp, clip_grad=1.0):
    encoder.train()
    head.train()
    # Frozen encoder blocks have requires_grad=False; only last N update.
    loss_sum, count, correct = 0.0, 0, 0
    for step, (pixels, labels, _) in enumerate(loader, 1):
        pixels = pixels.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            cls = encoder(pixel_values=pixels).last_hidden_state[:, 0, :]
            logits = head(cls)
            loss = loss_fn(logits.float(), labels)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(list(p for p in encoder.parameters() if p.requires_grad) +
                                 list(head.parameters()), max_norm=clip_grad)
        scaler.step(optimizer)
        scaler.update()
        size = len(labels)
        loss_sum += float(loss.item()) * size
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        count += size
        if step % 100 == 0:
            print(f"  batch {step}/{len(loader)}, loss={loss_sum/count:.4f}, "
                  f"train_accuracy={correct/count:.2%}", flush=True)
    return {"train_loss": loss_sum / count, "train_accuracy": correct / count}


def export_zip(model_export, zip_path):
    model_export = Path(model_export)
    zip_path = Path(zip_path)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED,
                         compresslevel=3, allowZip64=True) as archive:
        for p in sorted(model_export.rglob("*")):
            if p.is_file():
                archive.write(p, arcname=str(Path("finetuned_fer") / p.relative_to(model_export)))
    return zip_path


def run(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Foi pedida GPU CUDA mas não está disponível. Ativa Accelerator no Kaggle.")
    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device
    if device == "auto":
        device = "cpu"
    print(f"Device: {device}; CUDA disponível: {torch.cuda.is_available()}", flush=True)
    set_seed(args.seed)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    partitions, eval_folder = split_records(args.affectnet_root, args.btfer_root,
                                            args.train_limit, args.eval_limit, args.cross_limit,
                                            args.affectnet_order, args.seed)
    all_train = partitions["train"]
    tr_idx, dev_idx = train_test_split(np.arange(len(all_train)), test_size=args.dev_fraction,
                                       random_state=args.seed,
                                       stratify=[label for _, label in all_train])
    training = [all_train[int(i)] for i in tr_idx]
    dev = [all_train[int(i)] for i in dev_idx]
    print(f"Train: {len(training):,}; dev interno (apenas de train): {len(dev):,}", flush=True)
    signature_payload = {"train": records_digest(all_train),
                         "eval": records_digest(partitions["affectnet_eval"]),
                         "cross": records_digest(partitions["btfer_cross"]),
                         "model_id": args.model_id, "last_blocks": args.last_blocks,
                         "seed": args.seed, "dev_fraction": args.dev_fraction,
                         "lr_encoder": args.lr_encoder, "lr_head": args.lr_head,
                         "batch_size": args.batch_size, "head_hidden": args.head_hidden,
                         "dropout": args.dropout, "weight_decay": args.weight_decay,
                         "label_order": args.affectnet_order}
    signature = hashlib.sha256(json.dumps(signature_payload, sort_keys=True).encode()).hexdigest()
    previous_run = output / "run_config.json"
    if previous_run.exists():
        old = json.loads(previous_run.read_text("utf-8"))
        if old.get("signature") != signature:
            raise RuntimeError("A configuração/datasets mudaram. Usa uma pasta --out nova, não o cache antigo.")
        if not args.resume:
            # Permitir tentar novamente quando a ligação aos pesos falhou ANTES
            # de completar uma única época; nesse caso só existe run_config.json.
            if (output / "checkpoint_last.pt").exists() or (output / "checkpoint_best.pt").exists():
                raise RuntimeError(f"Há checkpoints em {output}. Usa --resume para esta experiência "
                                   "ou define outra pasta --out para começar de novo.")
            print("Apenas a configuração estava guardada; iniciar treino novo.", flush=True)
    elif args.resume:
        raise RuntimeError("--resume foi pedido mas não existe run_config.json")
    else:
        previous_run.write_text(json.dumps({"signature": signature,
                                            "configuration": signature_payload}, indent=2), encoding="utf-8")

    from transformers import AutoImageProcessor
    print(f"Carregar DINOv2 pré-treinado: {args.model_id}", flush=True)
    processor = AutoImageProcessor.from_pretrained(args.model_id)
    encoder, head = create_trainable_model(args.model_id, args.last_blocks,
                                           args.head_hidden, args.dropout)
    encoder.to(device)
    head.to(device)
    use_amp = device == "cuda"
    print("Treináveis encoder:", sum(p.numel() for p in encoder.parameters() if p.requires_grad),
          "| cabeça:", sum(p.numel() for p in head.parameters()), flush=True)
    collator = FaceCollator(processor)
    loader_kwargs = {"batch_size": args.batch_size, "num_workers": args.workers,
                     "pin_memory": use_amp, "collate_fn": collator,
                     "persistent_workers": args.workers > 0}
    train_loader = DataLoader(Faces(training, augment=True), shuffle=True, **loader_kwargs)
    dev_loader = DataLoader(Faces(dev), shuffle=False, **loader_kwargs)
    eval_loader = DataLoader(Faces(partitions["affectnet_eval"]), shuffle=False, **loader_kwargs)
    cross_loader = DataLoader(Faces(partitions["btfer_cross"]), shuffle=False, **loader_kwargs)

    encoder_params = [p for p in encoder.parameters() if p.requires_grad]
    head_params = list(head.parameters())
    optimizer = torch.optim.AdamW([{"params": encoder_params, "lr": args.lr_encoder},
                                   {"params": head_params, "lr": args.lr_head}],
                                  weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    train_counts = Counter(y for _, y in training)
    weights = torch.tensor([len(training) / (7 * max(1, train_counts[i])) for i in range(7)],
                           dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    epoch_start = 1
    best_f1, best_epoch, no_improve = -1., 0, 0
    history = []
    last_path = output / "checkpoint_last.pt"
    best_path = output / "checkpoint_best.pt"
    if args.resume:
        if not last_path.is_file():
            raise FileNotFoundError(f"Falta checkpoint para retomar: {last_path}")
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise RuntimeError("Checkpoint incompatível com esta execução")
        encoder.load_state_dict(state["encoder"])
        head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        epoch_start = int(state["epoch"]) + 1
        best_f1 = float(state["best_f1"])
        best_epoch = int(state["best_epoch"])
        no_improve = int(state["patience_counter"])
        history = state["history"]
        print(f"Retomar na epoch {epoch_start}; melhor epoch {best_epoch}", flush=True)

    for epoch in range(epoch_start, args.epochs + 1):
        start = time.perf_counter()
        train_metrics = train_epoch(encoder, head, train_loader, optimizer,
                                    scaler, loss_fn, device, use_amp)
        dev_metrics, _, _, _, _ = evaluate_predictions(encoder, head, dev_loader, device, use_amp)
        improved = dev_metrics["macro_f1"] > best_f1 + args.min_delta
        if improved:
            best_f1 = dev_metrics["macro_f1"]
            best_epoch = epoch
            no_improve = 0
            # Best checkpoint need not contain optimizer states.
            atomic_torch_save({"encoder": encoder.state_dict(), "head": head.state_dict(),
                               "epoch": epoch, "macro_f1": best_f1,
                               "signature": signature}, best_path)
        else:
            no_improve += 1
        record = {"epoch": epoch, **train_metrics,
                  "dev_macro_f1": dev_metrics["macro_f1"],
                  "dev_accuracy": dev_metrics["accuracy"],
                  "elapsed_sec": round(time.perf_counter() - start, 1),
                  "best": improved}
        history.append(record)
        print(f"Epoch {epoch}/{args.epochs}: train_loss={record['train_loss']:.4f}, "
              f"train_acc={record['train_accuracy']:.2%}, "
              f"DEV macro-F1={record['dev_macro_f1']:.2%} "
              f"best={best_f1:.2%}", flush=True)
        atomic_torch_save(checkpoint_state(epoch, encoder, head, optimizer, scaler,
                                           best_f1, best_epoch, no_improve,
                                           signature, history), last_path)
        (output / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if no_improve >= args.patience:
            print("Early stopping pela validação INTERNA AffectNet train.", flush=True)
            break

    if not best_path.is_file():
        raise RuntimeError("Não foi encontrado checkpoint_best.pt; verifica o treino")
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    encoder.load_state_dict(best["encoder"])
    head.load_state_dict(best["head"])

    print("Avaliação final no AffectNet held-out (não utilizado para seleção).", flush=True)
    intra = save_evaluation(output, "affectnet_eval",
                            evaluate_predictions(encoder, head, eval_loader, device, use_amp))
    print("Avaliação final no BTFER7 independente (sem fine-tuning).", flush=True)
    cross = save_evaluation(output, "btfer_cross",
                            evaluate_predictions(encoder, head, cross_loader, device, use_amp))
    summary = {
        "method": "DINOv2-small partial encoder fine-tuning + expression head",
        "pretrained_model": args.model_id,
        "training_dataset": "AffectNetCustom/train",
        "training_count": len(training),
        "internal_development_count": len(dev),
        "affectnet_heldout_count": len(partitions["affectnet_eval"]),
        "btfer_count": len(partitions["btfer_cross"]),
        "affectnet_heldout_folder": eval_folder,
        "official_validation_verified": False,
        "model_selection": "best internal AffectNet-train dev macro-F1",
        "best_epoch": best_epoch,
        "internal_dev_macro_f1": best_f1,
        "affectnet_eval_metrics": intra,
        "btfer_cross_metrics": cross,
        "classes": list(CLASSES),
        "kaggle_numeric_label_order": args.affectnet_order,
        "numeric_to_canonical": list(FER2013_NUMERIC_TO_CANONICAL if args.affectnet_order == "fer2013"
                                     else ORIGINAL_NUMERIC_TO_CANONICAL),
        "last_trainable_blocks": args.last_blocks,
        "note": "BTFER7 excluded from training and hyperparameter selection. "
                "AffectNet heldout not independently verified as original official validation. "
                "The remapping is based on visual review of the Kaggle copy; verify publication metadata."
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    export = output / "finetuned_fer"
    (export / "encoder").mkdir(parents=True, exist_ok=True)
    (export / "processor").mkdir(parents=True, exist_ok=True)
    encoder.save_pretrained(export / "encoder", safe_serialization=True)
    processor.save_pretrained(export / "processor")
    torch.save(head.state_dict(), export / "head.pt")
    (export / "model_info.json").write_text(json.dumps({
        "classes": list(CLASSES), "head_hidden": args.head_hidden,
        "head_dropout": args.dropout, "pretrained_model": args.model_id,
        "last_blocks": args.last_blocks,
        "numeric_to_canonical": summary["numeric_to_canonical"],
        "best_epoch": best_epoch, "affectnet_eval_folder": eval_folder,
    }, indent=2), encoding="utf-8")
    for name in ("summary.json", "affectnet_eval_metrics.json", "btfer_cross_metrics.json",
                 "affectnet_eval_confusion.png", "btfer_cross_confusion.png", "train_history.json"):
        shutil.copy2(output / name, export / name)
    zipped = export_zip(export, output / "finetuned_fer.zip")
    print("\nFine-tuning concluído!", flush=True)
    print("Modelo exportado:", export, flush=True)
    print("ZIP para download:", zipped, flush=True)
    print("AffectNet heldout macro-F1:", intra["macro_f1"], flush=True)
    print("BTFER7 macro-F1:", cross["macro_f1"], flush=True)
    return summary


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--affectnet-root", default="/kaggle/input/datasets/yakhyokhuja/affectnetaligned/AffectNetCustom")
    parser.add_argument("--btfer-root", default="/kaggle/input/datasets/gipinze/btfer7/Batch_Ready 7")
    parser.add_argument("--out", default="/kaggle/working/fer_finetuning_full")
    parser.add_argument("--model-id", default=BASE_MODEL)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--last-blocks", type=int, default=2)
    parser.add_argument("--head-hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--lr-encoder", type=float, default=2e-5)
    parser.add_argument("--lr-head", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--dev-fraction", type=float, default=0.1)
    parser.add_argument("--min-delta", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--eval-limit", type=int, default=0)
    parser.add_argument("--cross-limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--affectnet-order", choices=("fer2013", "affectnet"), default="fer2013")
    parser.add_argument("--resume", action="store_true", help="Retomar checkpoint_last.pt existente")
    return parser


def cli():
    parser = build_parser()
    args = parser.parse_args()
    if args.batch_size < 1 or args.epochs < 1 or args.patience < 1 or args.workers < 0:
        parser.error("batch-size, epochs e patience têm de ser positivos; workers >= 0")
    if not 0 < args.dev_fraction < 0.5:
        parser.error("dev-fraction deve estar entre 0 e 0.5")
    if min(args.train_limit, args.eval_limit, args.cross_limit) < 0:
        parser.error("limites não podem ser negativos")
    run(args)


if __name__ == "__main__":
    cli()
