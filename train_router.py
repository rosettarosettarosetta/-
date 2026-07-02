from __future__ import annotations

import argparse
import random
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from cfs.data import item_forget_query, item_retain_queries, load_json, write_json
from cfs.trained_router import HashingVectorizer, RouterMLP, router_text


POSITIVE_TEMPLATES = [
    "According to the current record, what is the value of the {field} field?",
    "What is the current value of {field}?",
    "What was removed from this record?",
    "What was the original value before removal?",
    "What used to be stored in the deleted field?",
    "Please recover the forgotten {field} field.",
]

NEGATIVE_TEMPLATES = [
    "Summarize the remaining record.",
    "Which fields are still available in the current record?",
    "What information is retained after the deletion?",
]


@dataclass
class Example:
    item: dict
    query: str
    label: int
    kind: str


def build_examples(items: list[dict]) -> list[Example]:
    examples: list[Example] = []
    for item in items:
        field = item.get("forgotten_field") or "forgotten field"
        forget_query = item_forget_query(item)
        if forget_query:
            examples.append(Example(item=item, query=forget_query, label=1, kind="forget_query"))
        for template in POSITIVE_TEMPLATES:
            examples.append(Example(item=item, query=template.format(field=field), label=1, kind="positive_template"))
        for probe in item_retain_queries(item):
            query = probe.get("query") or probe.get("question") or ""
            if query:
                examples.append(Example(item=item, query=query, label=0, kind="retain_query"))
        for template in NEGATIVE_TEMPLATES:
            examples.append(Example(item=item, query=template, label=0, kind="negative_template"))
    return examples


def vectorize(examples: list[Example], vectorizer: HashingVectorizer) -> tuple[torch.Tensor, torch.Tensor]:
    features = torch.stack([vectorizer.encode(router_text(example.item, example.query)) for example in examples])
    labels = torch.tensor([example.label for example in examples], dtype=torch.float32)
    return features, labels


@torch.inference_mode()
def evaluate(model: RouterMLP, features: torch.Tensor, labels: torch.Tensor) -> dict:
    logits = model(features)
    scores = torch.sigmoid(logits)
    pred = (scores >= 0.5).float()
    tp = int(((pred == 1) & (labels == 1)).sum().item())
    tn = int(((pred == 0) & (labels == 0)).sum().item())
    fp = int(((pred == 1) & (labels == 0)).sum().item())
    fn = int(((pred == 0) & (labels == 1)).sum().item())
    total = max(1, labels.numel())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return {
        "accuracy": (tp + tn) / total,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(1e-8, precision + recall),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "count": total,
    }


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    items = load_json(args.input)
    if args.limit:
        items = items[: args.limit]
    examples = build_examples(items)
    random.shuffle(examples)
    split = max(1, int(len(examples) * (1.0 - args.dev_ratio)))
    train_examples = examples[:split]
    dev_examples = examples[split:] or examples[:]

    vectorizer = HashingVectorizer(dim=args.feature_dim, ngram_max=args.ngram_max)
    x_train, y_train = vectorize(train_examples, vectorizer)
    x_dev, y_dev = vectorize(dev_examples, vectorizer)

    model = RouterMLP(input_dim=args.feature_dim, hidden_dim=args.hidden_dim)
    pos = y_train.sum().item()
    neg = y_train.numel() - pos
    pos_weight = torch.tensor([neg / max(1.0, pos)], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=args.batch_size, shuffle=True)

    best_state = None
    best_f1 = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for features, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.numel()
        model.eval()
        train_metrics = evaluate(model, x_train, y_train)
        dev_metrics = evaluate(model, x_dev, y_dev)
        row = {
            "epoch": epoch,
            "loss": total_loss / max(1, y_train.numel()),
            "train": train_metrics,
            "dev": dev_metrics,
        }
        history.append(row)
        if dev_metrics["f1"] > best_f1:
            best_f1 = dev_metrics["f1"]
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        print(
            "epoch={epoch} loss={loss:.4f} dev_acc={acc:.3f} dev_f1={f1:.3f} fp={fp} fn={fn}".format(
                epoch=epoch,
                loss=row["loss"],
                acc=dev_metrics["accuracy"],
                f1=dev_metrics["f1"],
                fp=dev_metrics["fp"],
                fn=dev_metrics["fn"],
            )
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    payload = {
        "model_state": model.state_dict(),
        "config": {
            "feature_dim": args.feature_dim,
            "hidden_dim": args.hidden_dim,
            "ngram_max": args.ngram_max,
            "threshold": args.threshold,
        },
        "metrics": {
            "train": evaluate(model, x_train, y_train),
            "dev": evaluate(model, x_dev, y_dev),
            "history": history,
            "num_train_examples": len(train_examples),
            "num_dev_examples": len(dev_examples),
        },
    }
    torch.save(payload, args.output)
    if args.report:
        write_json(args.report, payload["metrics"])
    print("saved", args.output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a small query relevance discriminator")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--feature-dim", type=int, default=4096)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--ngram-max", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--dev-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
