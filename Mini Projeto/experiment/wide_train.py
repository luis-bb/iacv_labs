"""Treinar B–E com o mesmo protocolo, sem alterar os pesos do primeiro ensaio."""
import copy
from collections import defaultdict

from torch.nn import functional as F
from .wide import BASE, CACHE, DEVICE, OUT, SEED, YOLO, Path, csv, json, records, torch

GROUPS = {"b": ["ra"], "c": ["ra", "b3d"],
          "d": ["ra", "b3d", "random"], "e": ["ra", "b3d", "top"]}


def load():
    OUT.mkdir(parents=True, exist_ok=True)
    bank = defaultdict(list)
    holdout = {r["sha256"] for r in records() if not r["split"].endswith("_train")}
    manifest = []
    hashes = set()
    for group in ("ra", "b3d", "vis", "val"):
        rows = json.loads((CACHE / f"{group}.json").read_text())
        data = torch.load(CACHE / f"{group}.pt", map_location="cpu", weights_only=True)
        for r, parts in zip(rows, data, strict=True):
            sha = r["sha256"]
            if group != "val":
                assert sha not in holdout and sha not in hashes, r["name"]
                hashes.add(sha)
            for src in r.get("sets", [r["split"]]):
                manifest.append([src, r["name"], len(r["boxes"]), sha,
                                 sum(len(p[2]) for p in parts)])
                for lvl, x, y in parts:
                    bank[src, lvl].append((x, y))
    with (OUT / "manifest.csv").open("w", newline="") as f:
        csv.writer(f).writerows([["source", "file", "vehicles", "sha256", "anchors"], *manifest])
    return {k: tuple(torch.cat(t).to(DEVICE).float() for t in zip(*v)) for k, v in bank.items()}


def logits(branch, x):
    m = branch[1][1]
    h = F.linear(x, m.conv.weight[:, :, 0, 0])
    h = F.batch_norm(h, m.bn.running_mean, m.bn.running_var, m.bn.weight,
                     m.bn.bias, training=False, eps=m.bn.eps)
    out = branch[2]
    return F.linear(F.silu(h), out.weight[9:11, :, 0, 0], out.bias[9:11])


def run():
    bank = load()
    yolo = YOLO(str(BASE))
    ref = yolo.model.eval().requires_grad_(False).to(DEVICE)
    original = ref.model[-1].cv3
    assert [ref.names[i] for i in [9, 10]] == ["large vehicle", "small vehicle"]
    anchors = {k: logits(original[k[1]], x) for k, (x, _) in bank.items()}
    for key, (x, y) in bank.items():
        print(key, len(x), int((y >= .5).sum()), flush=True)
    history = []
    for tag, sources in GROUPS.items():
        net = copy.deepcopy(ref)
        heads = net.model[-1].cv3
        last = [p for h in heads for p in h[2].requires_grad_(True).parameters()]
        opt = torch.optim.Adam(last, lr=.003)
        best = float("inf")
        chosen = 0

        def objective(src, train):
            total = 0.
            count = sum(len(x) for (s, _), (x, _) in bank.items() if s == src)
            for i, head in enumerate(heads):
                key = (src, i)
                if key not in bank:
                    continue
                x, iou = bank[key]
                for start in range(0, len(x), 16384):
                    ix = slice(start, start + 16384)
                    target = torch.where(iou[ix] >= .5, iou[ix].clamp(.55, .93), 0.)
                    z = logits(head, x[ix])
                    bce = F.binary_cross_entropy_with_logits(z.max(1).values, target, reduction="sum")
                    value = (bce + .20 * (z - anchors[key][ix]).square().sum() / 2) / count
                    if train:
                        (value / len(sources)).backward()
                    total += value.detach()
            return float(total)

        for step in range(1, 41):
            if step == 9:
                hidden = [p for h in heads for p in h[1][1].conv.requires_grad_(True).parameters()]
                opt.add_param_group(dict(params=hidden, lr=.00015))
            opt.zero_grad()
            train = sum(objective(src, True) for src in sources) / len(sources)
            opt.step()
            with torch.no_grad():
                rv, bv = objective("ra_val", False), objective("b3d_val", False)
                val = .5 * (rv + bv)
            history.append([tag, step, train, rv, bv, val])
            if val < best:
                chosen, best = step, val
                state = copy.deepcopy(heads.state_dict())
            if step >= 16 and step - chosen >= 8:
                break
        heads.load_state_dict(state)
        print(tag, chosen, best, flush=True)
        ckpt = {k: v for k, v in yolo.ckpt.items()
                if k not in ("model", "train_results", "train_metrics", "ema", "optimizer")}
        ckpt["model"] = net.cpu().half().eval().requires_grad_(False)
        ckpt["adaptation"] = dict(data=sources, seed=SEED, step=chosen, validation=best)
        ckpt["train_args"] = dict(ckpt["train_args"], task="obb", data="+".join(sources))
        path = Path(f"models/yolo11s-obb-{tag}.pt")
        torch.save(ckpt, path)
        assert YOLO(str(path)).task == "obb"
    with (OUT / "loss.csv").open("w", newline="") as f:
        csv.writer(f).writerows([["model", "step", "train_before", "ra_val", "b3d_val", "val"], *history])


if __name__ == "__main__":
    run()
