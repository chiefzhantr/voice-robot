"""Fine-tune DistilBERT on the command dataset (Method 2).

    python data/make_dataset.py
    python train_bert.py --epochs 3          # ~2 min on a Colab T4, ~10 min on a laptop CPU

Saves the model to models/distilbert/ and prints validation accuracy per head.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from voicebot.parsers.bert import BASE_MODEL, HEADS, MultiHeadClassifier, label_ids


def load(path):
    return [json.loads(line) for line in open(path)]


def batches(rows, tokenizer, bs, shuffle, max_len):
    def collate(batch):
        enc = tokenizer([r["text"] for r in batch], padding=True, truncation=True,
                        max_length=max_len, return_tensors="pt")
        labels = {k: torch.tensor([label_ids(r)[k] for r in batch]) for k in HEADS}
        return enc, labels

    return DataLoader(rows, batch_size=bs, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = {k: 0 for k in HEADS}
    exact, n = 0, 0
    for enc, labels in loader:
        enc = enc.to(device)
        logits = model(enc["input_ids"], enc["attention_mask"])
        all_ok = torch.ones(len(enc["input_ids"]), dtype=torch.bool, device=device)
        for k in HEADS:
            ok = logits[k].argmax(-1) == labels[k].to(device)
            correct[k] += ok.sum().item()
            all_ok &= ok
        exact += all_ok.sum().item()
        n += len(enc["input_ids"])
    return {**{k: v / n for k, v in correct.items()}, "exact_match": exact / n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="models/distilbert")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-len", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="use only N training rows (quick test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="cuda / cpu / mps (mps crashes on some macOS versions)")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    train = load(Path(args.data) / "train.jsonl")[: args.limit]
    val = load(Path(args.data) / "val.jsonl")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = MultiHeadClassifier(BASE_MODEL).to(device)

    train_loader = batches(train, tokenizer, args.bs, True, args.max_len)
    val_loader = batches(val, tokenizer, 128, False, args.max_len)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total = args.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / total))
    loss_fn = torch.nn.CrossEntropyLoss()

    best, history = -1.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for enc, labels in train_loader:
            enc = enc.to(device)
            logits = model(enc["input_ids"], enc["attention_mask"])
            loss = sum(loss_fn(logits[k], labels[k].to(device)) for k in HEADS)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item()
        metrics = evaluate(model, val_loader, device)
        metrics.update(epoch=epoch, train_loss=running / len(train_loader), seconds=time.time() - t0)
        history.append(metrics)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}))

        if metrics["exact_match"] > best:
            best = metrics["exact_match"]
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            model.encoder.save_pretrained(out / "encoder")
            tokenizer.save_pretrained(out / "tokenizer")
            torch.save(model.heads.state_dict(), out / "heads.pt")
            (out / "config.json").write_text(json.dumps({"max_len": args.max_len, "base": BASE_MODEL}))
    Path(args.out, "history.json").write_text(json.dumps(history, indent=2))
    print(f"best val exact match: {best:.4f}  -> saved to {args.out}")


if __name__ == "__main__":
    main()
