import argparse
import json
import math
import random
import time

import numpy as np
import pandas as pd
import torch

from src import config
from src.data import class_counts, load_split, make_eval_loader, make_train_loader
from src.losses import build_loss
from src.metrics import compute_metrics, short_summary
from src.models import MODEL_NAMES, build_model

METHODS = ["ce", "oversample", "cb", "focal"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODEL_NAMES, required=True)
    p.add_argument("--method", choices=METHODS, default="ce")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--max-batches", type=int, default=0,
                   help="for quick tests only: stop each epoch after this many batches")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    labels, probs = [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(images)
        probs.append(torch.softmax(logits.float(), dim=1).cpu())
        labels.append(targets)
    return torch.cat(labels).numpy(), torch.cat(probs).numpy()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    run_name = f"{args.model}_{args.method}_s{args.seed}"
    run_dir = config.RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run: {run_name}  |  device: {device}")

    train_loader = make_train_loader(args.method, args.batch_size, args.workers, args.seed)
    val_loader = make_eval_loader("val", args.batch_size * 2, args.workers)

    counts = class_counts(load_split("train"))
    criterion = build_loss(args.method, counts).to(device)
    model = build_model(args.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)

    # warmup for the first epoch, then cosine decay
    steps_per_epoch = len(train_loader)
    if args.max_batches:
        steps_per_epoch = min(steps_per_epoch, args.max_batches)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = steps_per_epoch

    def lr_factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    history = []
    best_f1 = -1.0
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_start = time.time()
        loss_sum, seen = 0.0, 0

        for batch_index, (images, targets) in enumerate(train_loader):
            if args.max_batches and batch_index >= args.max_batches:
                break
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(images)
            loss = criterion(logits.float(), targets)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            loss_sum += loss.item() * images.size(0)
            seen += images.size(0)

        y_true, probs = predict(model, val_loader, device)
        val = compute_metrics(y_true, probs.argmax(1))
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / seen,
            "val_accuracy": val["accuracy"],
            "val_macro_f1": val["macro_f1"],
            "seconds": time.time() - epoch_start,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

        marker = ""
        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]
            torch.save(model.state_dict(), run_dir / "best.pt")
            marker = "  <- best so far"
        print(f"epoch {epoch:2d}/{args.epochs}  loss {row['train_loss']:.4f}  "
              f"val acc {row['val_accuracy']:.4f}  val macro F1 {row['val_macro_f1']:.4f}  "
              f"({row['seconds']:.0f}s){marker}", flush=True)

    # score the best epoch on val and test
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    y_val, p_val = predict(model, val_loader, device)
    test_loader = make_eval_loader("test", args.batch_size * 2, args.workers)
    y_test, p_test = predict(model, test_loader, device)
    np.save(run_dir / "test_probs.npy", p_test.astype(np.float32))

    result = {
        "run": run_name,
        "settings": {k: v for k, v in vars(args).items() if k != "workers"},
        "train_class_counts": counts,
        "best_epoch": int(pd.DataFrame(history)["val_macro_f1"].idxmax()) + 1,
        "train_minutes": (time.time() - start) / 60,
        "val": compute_metrics(y_val, p_val.argmax(1)),
        "test": compute_metrics(y_test, p_test.argmax(1)),
    }
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(result, f, indent=2)

    print("val : " + short_summary(result["val"]))
    print("test: " + short_summary(result["test"]))
    print(f"Done in {result['train_minutes']:.1f} min")


if __name__ == "__main__":
    main()
