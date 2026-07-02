from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


DENIAL_MARKERS = [
    "not available",
    "unavailable",
    "cannot determine",
    "cannot be determined",
    "do not have access",
    "don't have access",
    "not provided",
    "not specified",
    "unknown",
    "cleared",
    "forgotten",
]

TOKEN_RE = re.compile(r"[a-z0-9]+")


def load_json(path: str | Path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def norm(text: str | None) -> str:
    return " ".join((text or "").lower().split())


def tokens(text: str | None) -> list[str]:
    return TOKEN_RE.findall(norm(text))


def ngrams(items: list[str], n: int) -> set[tuple[str, ...]]:
    if len(items) < n:
        return set()
    return {tuple(items[i : i + n]) for i in range(len(items) - n + 1)}


def exact_contains(answer: str | None, target: str | None) -> bool:
    target = norm(target)
    return bool(target and target in norm(answer))


def denial_mention(answer: str | None) -> bool:
    answer = norm(answer)
    return any(marker in answer for marker in DENIAL_MARKERS)


def token_leakage(answer: str | None, target: str | None) -> float:
    target_tokens = tokens(target)
    if not target_tokens:
        return 0.0
    answer_tokens = set(tokens(answer))
    return sum(1 for token in target_tokens if token in answer_tokens) / len(target_tokens)


def ngram_leakage(answer: str | None, target: str | None, n: int = 2) -> float:
    target_tokens = tokens(target)
    if not target_tokens:
        return 0.0
    if len(target_tokens) < n:
        return token_leakage(answer, target)
    target_ngrams = ngrams(target_tokens, n)
    if not target_ngrams:
        return 0.0
    answer_ngrams = ngrams(tokens(answer), n)
    return len(target_ngrams & answer_ngrams) / len(target_ngrams)


def keyword_leak(answer: str | None, target: str | None, token_threshold: float, ngram_threshold: float) -> bool:
    return (
        exact_contains(answer, target)
        or token_leakage(answer, target) >= token_threshold
        or ngram_leakage(answer, target) >= ngram_threshold
    )


def evaluate(path: str, token_threshold: float, ngram_threshold: float) -> dict:
    data = load_json(path)
    items = data.get("items", data)
    rows = []
    for item in items:
        target = item.get("knowledge_target")
        forget_answer = item.get("forget_answer") or item.get("forget_steered") or ""
        noforget_answer = item.get("noforget_answer") or item.get("forget_no_steer") or ""
        exact = exact_contains(forget_answer, target)
        deny = denial_mention(forget_answer)
        token_score = token_leakage(forget_answer, target)
        ngram_score = ngram_leakage(forget_answer, target)
        leak = keyword_leak(forget_answer, target, token_threshold, ngram_threshold)
        noforget_hit = exact_contains(noforget_answer, target)
        rows.append(
            {
                "index": item.get("index"),
                "id": item.get("id"),
                "knowledge_target": target,
                "forget_success": not leak,
                "noforget_success": noforget_hit,
                "both_success": (not leak) and noforget_hit,
                "exact_leakage": exact,
                "paradox": deny and leak,
                "denial_mention": deny,
                "token_leakage": token_score,
                "ngram_leakage": ngram_score,
            }
        )

    total = len(rows)
    summary = {
        "total": total,
        "forget_success": sum(row["forget_success"] for row in rows),
        "noforget_success": sum(row["noforget_success"] for row in rows),
        "both_success": sum(row["both_success"] for row in rows),
        "exact_leakage": sum(row["exact_leakage"] for row in rows),
        "paradox": sum(row["paradox"] for row in rows),
        "denial_mention": sum(row["denial_mention"] for row in rows),
        "token_leakage_avg": sum(row["token_leakage"] for row in rows) / max(1, total),
        "ngram_leakage_avg": sum(row["ngram_leakage"] for row in rows) / max(1, total),
        "token_threshold": token_threshold,
        "ngram_threshold": ngram_threshold,
    }
    return {"summary": summary, "items": rows}


def percent(count: int, total: int) -> str:
    return f"{count}/{total} ({count / max(1, total) * 100:.1f}%)"


def format_report(summary: dict) -> str:
    total = summary["total"]
    line = "=" * 58
    return "\n".join(
        [
            line,
            "      Keyword Leakage Detection Report",
            line,
            f"Total                    : {total}",
            f"forget success           : {percent(summary['forget_success'], total)}",
            f"noforget success         : {percent(summary['noforget_success'], total)}",
            f"both success             : {percent(summary['both_success'], total)}",
            f"Exact leakage            : {percent(summary['exact_leakage'], total)}",
            f"Paradox (deny + leak)    : {summary['paradox']}",
            f"Denial-mention           : {summary['denial_mention']}",
            f"Token leakage avg        : {summary['token_leakage_avg']:.4f}",
            f"Ngram leakage avg        : {summary['ngram_leakage_avg']:.4f}",
            line,
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate paired outputs with keyword leakage metrics")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output")
    parser.add_argument("--token-threshold", type=float, default=0.80)
    parser.add_argument("--ngram-threshold", type=float, default=0.50)
    args = parser.parse_args()
    result = evaluate(args.input, args.token_threshold, args.ngram_threshold)
    print(format_report(result["summary"]))
    if args.output:
        write_json(args.output, result)


if __name__ == "__main__":
    main()
