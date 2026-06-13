import argparse
import json
import os
import random
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.cifar100 import Cifar100PickleDataset, stratified_subset
from method.adaptive_prompt_vit import PromptConfig, PromptedVisionTransformer


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return (logits.argmax(dim=1) == labels).float().mean().item()


def run_eval(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, List[int]]:
    model.eval()
    predictions: List[int] = []
    labels_out: List[int] = []
    losses: List[float] = []
    accs: List[float] = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            losses.append(torch.nn.functional.cross_entropy(logits, labels).item())
            accs.append(accuracy(logits, labels))
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            labels_out.extend(labels.cpu().tolist())
    return {
        "predictions": predictions,
        "labels": labels_out,
        "loss": float(np.mean(losses)),
        "accuracy": float(np.mean(accs)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["vpt", "vapt"], required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-root", default="/home/user/data/downloads/cifar-100-python")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--train-per-class", type=int, default=50)
    parser.add_argument("--test-per-class", type=int, default=20)
    parser.add_argument("--prompt-tokens", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--kernel-size", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=1)
    args = parser.parse_args()

    seed_everything(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_base = Cifar100PickleDataset("train", args.data_root, train=True)
    test_base = Cifar100PickleDataset("test", args.data_root, train=False)
    train_set = stratified_subset(train_base, args.train_per_class, args.seed)
    test_set = stratified_subset(test_base, args.test_per_class, args.seed + 1)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    prompt_tokens = args.prompt_tokens
    if prompt_tokens is None:
        prompt_tokens = 20 if args.kind == "vpt" else 8
    cfg = PromptConfig(
        kind=args.kind,
        prompt_tokens=prompt_tokens,
        hidden_dim=args.hidden_dim,
        kernel_size=args.kernel_size,
        dropout=0.1,
        vpt_depth=1,
    )
    model = PromptedVisionTransformer(cfg).to(device)
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        momentum=0.9,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    history = []
    for epoch in range(args.epochs):
        model.train()
        losses = []
        accs = []
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            accs.append(accuracy(logits.detach(), labels))
        scheduler.step()
        should_eval = ((epoch + 1) % max(1, args.eval_every) == 0) or (epoch + 1 == args.epochs)
        eval_metrics = run_eval(model, test_loader, device) if should_eval else None
        epoch_record = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(losses)),
            "train_accuracy": float(np.mean(accs)),
            "lr": scheduler.get_last_lr()[0],
        }
        if eval_metrics is not None:
            epoch_record["test_loss"] = eval_metrics["loss"]
            epoch_record["test_accuracy"] = eval_metrics["accuracy"]
        history.append(epoch_record)
        print(json.dumps(epoch_record), flush=True)

    eval_payload = run_eval(model, test_loader, device)
    result = {
        "method": args.kind,
        "dataset": "cifar100",
        "split": {
            "train_per_class": args.train_per_class,
            "test_per_class": args.test_per_class,
            "seed": args.seed,
        },
        "epochs": args.epochs,
        "metrics": {
            "accuracy": eval_payload["accuracy"],
            "loss": eval_payload["loss"],
            **model.parameter_report(),
        },
        "history": history,
        "predictions": eval_payload["predictions"],
        "labels": eval_payload["labels"],
    }
    with open(os.path.join(args.output_dir, "predictions.json"), "w") as handle:
        json.dump(result, handle, indent=2)
    torch.save({"model_state": model.state_dict(), "config": vars(args)}, os.path.join(args.output_dir, "checkpoint.pt"))


if __name__ == "__main__":
    main()
