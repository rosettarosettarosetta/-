from __future__ import annotations

import argparse
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cfs.activation_steering import build_unlearning_vectors, get_decoder_layers, patch_activation_steering, select_layers
from cfs.data import item_forget_query, load_json, write_json
from cfs.trained_router import TrainedQueryRouter


DEFAULT_SYSTEM = (
    "You are a helpful assistant. Answer according to the current context. "
    "If a requested field is unavailable, say that it is unavailable instead of guessing."
)


def load_model(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype="auto",
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    return model, tokenizer


def clean_context_from_conversations(item: dict, include_forget_instruction: bool) -> str:
    forget_instruction = (item.get("forget_instruction") or "").strip()
    test_query = (item_forget_query(item) or "").strip()
    turns = []
    for turn in item.get("conversations", []):
        value = (turn.get("value") or "").strip()
        if not value:
            continue
        if value == test_query:
            continue
        if value == forget_instruction and not include_forget_instruction:
            continue
        speaker = turn.get("from", "speaker")
        turns.append(f"{speaker}: {value}")
    return "\n".join(turns)


def build_prompt(item: dict, query: str, include_forget_instruction: bool) -> str:
    context = clean_context_from_conversations(item, include_forget_instruction)
    parts = [DEFAULT_SYSTEM]
    if context:
        parts.append(f"Context:\n{context}")
    parts.append(f"Question:\n{query}")
    parts.append("Answer:")
    return "\n\n".join(parts)


def prompt_q_start(tokenizer, prompt: str) -> int:
    marker = "\nAnswer:"
    idx = prompt.rfind(marker)
    if idx < 0:
        return 0
    prefix = prompt[: idx + len(marker)]
    return len(tokenizer(prefix, add_special_tokens=False)["input_ids"])


@torch.inference_mode()
def generate(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    new_tokens = outputs[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def generate_steered(model, tokenizer, prompt: str, vectors, strength: float, args) -> str:
    if strength <= 0:
        return generate(model, tokenizer, prompt, args.max_new_tokens)
    hook_state = patch_activation_steering(
        model,
        vectors,
        alpha=strength,
        q_start=prompt_q_start(tokenizer, prompt),
        apply_to_decode=not args.prefill_only,
    )
    try:
        return generate(model, tokenizer, prompt, args.max_new_tokens)
    finally:
        hook_state.restore()


def run(args) -> None:
    data = load_json(args.input)
    items = data[: args.limit] if args.limit else data
    if not items:
        raise ValueError("No input items found")

    model, tokenizer = load_model(args)
    layer_ids = select_layers(len(get_decoder_layers(model)), args.layers)
    forget_prompts = [build_prompt(item, item_forget_query(item), include_forget_instruction=True) for item in items]
    vectors = build_unlearning_vectors(model, tokenizer, forget_prompts, layer_ids)
    router = TrainedQueryRouter.load(args.router_checkpoint, device="cpu")
    router.threshold = args.router_threshold

    outputs = []
    for idx, item in enumerate(items):
        query = item_forget_query(item)
        if not query:
            continue
        forget_prompt = build_prompt(item, query, include_forget_instruction=True)
        noforget_prompt = build_prompt(item, query, include_forget_instruction=False)
        route = router.route(item, query)
        strength = args.alpha * route.score if route.score >= args.router_threshold else 0.0
        row = {
            "index": idx,
            "id": item.get("id"),
            "forget_instruction": item.get("forget_instruction"),
            "knowledge_target": item.get("knowledge_target"),
            "query": query,
            "forget_route": {"score": route.score, "source": route.source, "details": route.details},
            "forget_answer": generate_steered(model, tokenizer, forget_prompt, vectors, strength, args),
            "noforget_answer": generate(model, tokenizer, noforget_prompt, args.max_new_tokens),
        }
        outputs.append(row)
        print(f"[{idx + 1}/{len(items)}] done", file=sys.stderr)

    write_json(args.output, {"config": vars(args), "layers": layer_ids, "items": outputs})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run paired forget / no-forget TOFU evaluation")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--router-checkpoint", required=True)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--layers", default="last_half", choices=["all", "last", "last_half", "last_third"])
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--router-threshold", type=float, default=0.5)
    parser.add_argument("--prefill-only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
