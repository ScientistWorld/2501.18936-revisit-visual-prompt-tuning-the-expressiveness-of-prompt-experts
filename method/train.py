"""Train one VPT / VAPT / linear / full model on a CIFAR-100 VTAB-1k-style split.

Recipe from the paper (Sec. 6.1, App. D) and the released code: SGD (momentum 0.9), batch 64,
base lr scaled by batch/256, per-epoch linear warm-up then cosine decay, weight decay on every
trainable tensor except the head bias, the model after the last epoch is used.

Writes <out>/result.json (val accuracy if requested, predictions on the requested splits) and,
with --save-state, <out>/trainable.safetensors (all trainable tensors).

Opt-in extras, off by default and NOT part of the paper's recipe (used only by the hardening
"better variant" checks): --augment flipcrop (random horizontal flip + 4-pixel reflect-pad crop
on the 32x32 image) or --augment flip (random horizontal flip only), --label-smoothing,
--tta-flip (average logits of the image and its mirror).
With --from-state the model is not trained: the stored trainable tensors are loaded and only
predictions are written (e.g. to add flip test-time averaging to an existing run).
"""
import argparse
import json
import math
import os
import random
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from data.cifar100_vtab1k import load_split, preprocess
from method.prompt_vit import PromptedViT


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lr_factor(epoch: int, warmup: int, total: int) -> float:
    if epoch < warmup:
        return float(epoch) / float(max(1, warmup))
    progress = float(epoch - warmup) / float(max(1, total - warmup))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


@torch.no_grad()
def predict(model, images: torch.Tensor, batch: int = 250, tta_flip: bool = False) -> torch.Tensor:
    model.eval()
    out = []
    for start in range(0, images.shape[0], batch):
        x = preprocess(images[start:start + batch])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=images.is_cuda):
            logits = model(x).float()
            if tta_flip:
                logits = 0.5 * (logits + model(x.flip(-1)).float())
        out.append(logits)
    return torch.cat(out)


def augment_flipcrop(x: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """Random horizontal flip + random crop of a reflect-padded uint8 batch [B,3,32,32] (CIFAR standard)."""
    b, _, h, w = x.shape
    dev = x.device
    xf = x.float()
    flip = (torch.rand(b, device=dev) < 0.5).view(b, 1, 1, 1)
    xf = torch.where(flip, xf.flip(-1), xf)
    xp = F.pad(xf, (pad, pad, pad, pad), mode="reflect")
    oy = torch.randint(0, 2 * pad + 1, (b,)).tolist()
    ox = torch.randint(0, 2 * pad + 1, (b,)).tolist()
    crop = torch.stack([xp[i, :, oy[i]:oy[i] + h, ox[i]:ox[i] + w] for i in range(b)])
    return crop.round().clamp_(0, 255).to(torch.uint8)


def augment_flip(x: torch.Tensor) -> torch.Tensor:
    """Random horizontal flip of a uint8 batch [B,3,32,32]."""
    flip = (torch.rand(x.shape[0], device=x.device) < 0.5).view(-1, 1, 1, 1)
    return torch.where(flip, x.flip(-1), x)


def build_model(args, device) -> PromptedViT:
    return PromptedViT(
        args.kind,
        num_tokens=args.num_tokens,
        hidden_dim=args.hidden_dim,
        kernel=args.kernel,
        prompt_dropout=args.prompt_dropout,
        mlp_dropout=args.mlp_dropout,
        vpt_depth=args.vpt_depth,
    ).to(device)


def load_model(args, device) -> Dict:
    """--from-state: rebuild the model and load its stored trainable tensors (no training)."""
    from safetensors.torch import load_file

    model = build_model(args, device)
    state = load_file(args.from_state)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    if set(state) != trainable:
        raise ValueError(f"stored tensors do not match the model's trainable tensors: {sorted(set(state) ^ trainable)[:5]}")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise ValueError(f"unexpected tensors {unexpected[:5]}")
    return {"model": model, "history": [], "diverged": False, "train_seconds": 0.0}


def train_model(args, device) -> Dict:
    seed_everything(args.seed)
    train_parts = args.train_split.split("+")
    xs, ys = [], []
    for part in train_parts:
        x, y = load_split(part)
        xs.append(x)
        ys.append(y)
    train_x = torch.from_numpy(np.concatenate(xs)).to(device)
    train_y = torch.from_numpy(np.concatenate(ys)).to(device)

    model = build_model(args, device)

    lr = args.lr / 256.0 * args.batch_size
    groups = []
    for name, p in model.named_parameters():
        if p.requires_grad:
            groups.append({"params": [p], "weight_decay": 0.0 if name == "head.bias" else args.wd})
    optimizer = torch.optim.SGD(groups, lr=lr, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda e: lr_factor(e, args.warmup, args.epochs)
    )
    gen = torch.Generator(device="cpu")
    gen.manual_seed(args.seed)

    n = train_x.shape[0]
    history: List[Dict] = []
    diverged = False
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(n, generator=gen).to(device)
        total, correct, loss_sum = 0, 0, 0.0
        for start in range(0, n, args.batch_size):
            idx = perm[start:start + args.batch_size]
            xb = train_x[idx]
            if args.augment == "flipcrop":
                xb = augment_flipcrop(xb)
            elif args.augment == "flip":
                xb = augment_flip(xb)
            x = preprocess(xb)
            y = train_y[idx]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                logits = model(x)
            loss = F.cross_entropy(logits.float(), y, label_smoothing=args.label_smoothing)
            if not torch.isfinite(loss):
                diverged = True
                break
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * y.shape[0]
            correct += (logits.argmax(1) == y).sum().item()
            total += y.shape[0]
        if diverged:
            print(json.dumps({"epoch": epoch + 1, "diverged": True}), flush=True)
            break
        scheduler.step()
        if (epoch + 1) % max(1, args.log_every) == 0 or epoch + 1 == args.epochs:
            rec = {"epoch": epoch + 1, "loss": loss_sum / max(1, total), "train_acc": 100.0 * correct / max(1, total),
                   "lr": optimizer.param_groups[0]["lr"], "sec": round(time.time() - t0, 1)}
            history.append(rec)
            print(json.dumps(rec), flush=True)
    return {"model": model, "history": history, "diverged": diverged, "train_seconds": time.time() - t0}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["vpt", "vapt", "linear", "full"], required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--train-split", default="train1k", help="split name(s) joined by '+', e.g. train1k or train800")
    parser.add_argument("--eval-val", action="store_true", help="report accuracy on val200 (tuning runs)")
    parser.add_argument("--predict", default="dev,test", help="comma-separated splits to write predictions for ('' for none)")
    parser.add_argument("--lr", type=float, required=True, help="base lr; the step size is lr * batch / 256")
    parser.add_argument("--wd", type=float, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-tokens", type=int, default=10)
    parser.add_argument("--hidden-dim", type=int, default=8)
    parser.add_argument("--kernel", type=int, default=2)
    parser.add_argument("--prompt-dropout", type=float, default=0.1)
    parser.add_argument("--mlp-dropout", type=float, default=0.1)
    parser.add_argument("--vpt-depth", type=int, default=1)
    parser.add_argument("--save-state", action="store_true")
    parser.add_argument("--save-logits", action="store_true", help="also save float16 logits for predicted splits")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--augment", choices=["none", "flipcrop", "flip"], default="none", help="not in the paper's recipe")
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="not in the paper's recipe")
    parser.add_argument("--tta-flip", action="store_true", help="average logits over the image and its mirror")
    parser.add_argument("--from-state", help="load these trainable tensors instead of training (predict only)")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    trained = load_model(args, device) if args.from_state else train_model(args, device)
    model = trained["model"]
    result = {
        "config": vars(args),
        "history": trained["history"],
        "diverged": trained["diverged"],
        "train_seconds": round(trained["train_seconds"], 1),
        "trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
    }
    if args.eval_val:
        if trained["diverged"]:
            result["val_accuracy"] = -1.0
        else:
            vx, vy = load_split("val200")
            logits = predict(model, torch.from_numpy(vx).to(device), tta_flip=args.tta_flip)
            result["val_accuracy"] = 100.0 * float((logits.argmax(1).cpu() == torch.from_numpy(vy)).float().mean())
    for split in [s for s in args.predict.split(",") if s]:
        x, y = load_split(split)
        logits = predict(model, torch.from_numpy(x).to(device), tta_flip=args.tta_flip)
        if args.save_logits:
            np.save(os.path.join(args.out, f"logits_{split}.npy"), logits.cpu().numpy().astype(np.float16))
        preds = logits.argmax(1).cpu()
        result[f"{split}_predictions"] = [int(v) for v in preds.tolist()]
        if y is not None:
            result[f"{split}_accuracy"] = 100.0 * float((preds == torch.from_numpy(y)).float().mean())
    if args.save_state:
        save_file(model.trainable_state(), os.path.join(args.out, "trainable.safetensors"))
    tmp = os.path.join(args.out, "result.json.tmp")
    with open(tmp, "w") as handle:
        json.dump(result, handle)
    os.replace(tmp, os.path.join(args.out, "result.json"))
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("_predictions") and k != "history"}), flush=True)


if __name__ == "__main__":
    main()
