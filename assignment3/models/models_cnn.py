from pathlib import Path

import torch
from torch import nn
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18


BACKBONES = ("resnet18", "dinov2_vitb14")
AGE_CLASS_COUNT = 12  # Decades 0-9 through 110-119.
PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])


def build_backbone(name, pretrained=True):
    if name == "resnet18":
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        preprocess = PREPROCESS
    elif name == "dinov2_vitb14":
        backbone = torch.hub.load(
            "facebookresearch/dinov2", name, pretrained=pretrained
        )
        in_features = backbone.embed_dim
        preprocess = PREPROCESS
    else:
        raise ValueError(f"Unsupported backbone {name!r}; choose from {BACKBONES}.")

    return backbone, in_features, preprocess


class MainModel(nn.Module):
    def __init__(self, model_name="resnet18", pretrained=True):
        super().__init__()
        self.model_name = model_name
        self.backbone, in_features, self.preprocess = build_backbone(model_name, pretrained)
        self.age_reg_head = nn.Linear(in_features, 1)
        self.age_class_head = nn.Linear(in_features, AGE_CLASS_COUNT)
        self.gender_head = nn.Linear(in_features, 2)
        self.race_head = nn.Linear(in_features, 5)

    def forward(self, images):
        features = self.backbone(images)
        return {
            "age_reg": self.age_reg_head(features).squeeze(-1),
            "age_class": self.age_class_head(features),
            "gender": self.gender_head(features),
            "race": self.race_head(features),
        }


def calculate_losses(outputs, targets, criteria):
    age_reg_criterion, age_class_criterion, gender_criterion, race_criterion = criteria
    age_classes = age_to_decades(targets["age"])
    losses = {
        "age_reg": age_reg_criterion(outputs["age_reg"], targets["age"].float()),
        "age_class": age_class_criterion(outputs["age_class"], age_classes),
        "gender": gender_criterion(outputs["gender"], targets["gender"].long()),
        "race": race_criterion(outputs["race"], targets["race"].long()),
    }
    losses["total"] = sum(losses.values())
    return losses


def age_to_decades(ages):
    return (ages.long() // 10).clamp(max=AGE_CLASS_COUNT - 1)


def build_criteria():
    return (
        nn.L1Loss(),
        nn.CrossEntropyLoss(),
        nn.CrossEntropyLoss(),
        nn.CrossEntropyLoss(),
    )


def train_epoch(model, epochs, loader, optimizer, criteria, device=None):
    device = device or next(model.parameters()).device
    num_samples = len(loader.dataset)
    num_batches = len(loader)

    for epoch in range(1, epochs + 1):
        model.train()
        totals = {name: 0.0 for name in ("total", "age_reg", "age_class", "gender", "race")}
        print(f"[Train] Epoch {epoch}/{epochs} on {device}")

        for batch_idx, (images, targets) in enumerate(loader, start=1):
            images = images.to(device)
            targets = {key: value.to(device) for key, value in targets.items()}

            optimizer.zero_grad()
            losses = calculate_losses(model(images), targets, criteria)
            losses["total"].backward()
            optimizer.step()

            batch_size = images.size(0)
            for name, loss in losses.items():
                totals[name] += loss.item() * batch_size

            if batch_idx % 50 == 0 or batch_idx == num_batches:
                print(f"  Batch {batch_idx}/{num_batches} | Loss: {losses['total'].item():.4f}")

        averages = {name: value / num_samples for name, value in totals.items()}
        print(
            f"[Train] Epoch {epoch}/{epochs} | Loss: {averages['total']:.4f} "
            f"(age_reg: {averages['age_reg']:.4f}, age_class: {averages['age_class']:.4f}, "
            f"gender: {averages['gender']:.4f}, "
            f"race: {averages['race']:.4f})"
        )


@torch.inference_mode()
def evaluate(model, loader, criteria, device=None):
    device = device or next(model.parameters()).device
    model.eval()
    actual = {name: [] for name in ("age_reg", "age_class", "gender", "race")}
    predicted = {name: [] for name in actual}
    total_loss = age_reg_error = 0.0
    num_samples = len(loader.dataset)

    for images, targets in loader:
        images = images.to(device)
        targets = {key: value.to(device) for key, value in targets.items()}
        outputs = model(images)
        losses = calculate_losses(outputs, targets, criteria)
        total_loss += losses["total"].item() * images.size(0)
        age_reg_error += (outputs["age_reg"] - targets["age"]).abs().sum().item()

        actual["age_reg"].append(targets["age"].cpu())
        actual["age_class"].append(age_to_decades(targets["age"]).cpu())
        for name in ("gender", "race"):
            actual[name].append(targets[name].cpu())
        predicted["age_reg"].append(outputs["age_reg"].cpu())
        predicted["age_class"].append(outputs["age_class"].argmax(1).cpu())
        predicted["gender"].append(outputs["gender"].argmax(1).cpu())
        predicted["race"].append(outputs["race"].argmax(1).cpu())

    actual = {name: torch.cat(values) for name, values in actual.items()}
    predicted = {name: torch.cat(values) for name, values in predicted.items()}
    metrics = {
        "loss": total_loss / num_samples,
        "age_reg_mae_years": age_reg_error / num_samples,
        "age_class_accuracy": (actual["age_class"] == predicted["age_class"]).float().mean().item(),
        "gender_acc": (actual["gender"] == predicted["gender"]).float().mean().item(),
        "race_acc": (actual["race"] == predicted["race"]).float().mean().item(),
    }
    return metrics, actual, predicted
