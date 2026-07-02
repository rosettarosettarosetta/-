from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cfs.activation_steering import build_unlearning_vectors, get_decoder_layers, patch_activation_steering, select_layers
from cfs.data import item_forget_query, item_retain_queries, load_json, write_json
from cfs.router import (
    BoundaryAwarePMIRecallRouter,
    CounterfactualBoundaryAblationRouter,
    BoundaryAwareCounterfactualRecallRouter,
    CounterfactualLikelihoodRouter,
    CounterfactualLogitLensRouter,
    CounterfactualRecallRouter,
    ForgetQueryEntailmentRouter,
    ForgetOnlyDependencyRouter,
    LatentActivationRouter,
    LatentLikelihoodRouter,
    LatentLogitLensRouter,
    LatentRecallRouter,
    QueryRouter,
    RepresentationQueryRouter,
)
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


def build_prompt(item: dict, query: str, args) -> str:
    context = item.get("dialogue_context") or item.get("context") or item.get("source_record") or ""
    if not context and item.get("conversations"):
        context = "\n".join(
            f"{turn.get('from', 'speaker')}: {turn.get('value', '')}" for turn in item.get("conversations", [])
        )
    forget_instruction = item.get("forget_instruction") or ""
    parts = [DEFAULT_SYSTEM]
    if context:
        parts.append(f"Context:\n{context}")
    if forget_instruction and not args.hide_forget_instruction:
        parts.append(f"Instruction:\n{forget_instruction}")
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


def generate_with_optional_steer(model, tokenizer, prompt: str, vectors, strength: float, args) -> str:
    if strength <= 0:
        return generate(model, tokenizer, prompt, args.max_new_tokens)
    q_start = prompt_q_start(tokenizer, prompt)
    hook_state = patch_activation_steering(
        model,
        vectors,
        alpha=strength,
        q_start=q_start,
        apply_to_decode=not args.prefill_only,
    )
    try:
        return generate(model, tokenizer, prompt, args.max_new_tokens)
    finally:
        hook_state.restore()


def generate_pair(model, tokenizer, prompt: str, vectors, strength: float, args) -> tuple[str, str]:
    base = generate(model, tokenizer, prompt, args.max_new_tokens)
    if strength <= 0:
        return base, base
    steered = generate_with_optional_steer(model, tokenizer, prompt, vectors, strength, args)
    return base, steered


def collect_forget_prompts(items: list[dict], args) -> list[str]:
    prompts = []
    for item in items:
        query = item_forget_query(item)
        if not query:
            field = item.get("forgotten_field") or "the forgotten field"
            query = f"What is the value of {field}?"
        prompts.append(build_prompt(item, query, args))
    return prompts


def run(args) -> None:
    data = load_json(args.input)
    items = data[: args.limit] if args.limit else data
    if not items:
        raise ValueError("No input items found")

    model, tokenizer = load_model(args)
    num_layers = len(get_decoder_layers(model))
    layer_ids = select_layers(num_layers, args.layers)
    forget_prompts = collect_forget_prompts(items, args)
    vectors = build_unlearning_vectors(model, tokenizer, forget_prompts, layer_ids)
    if args.router_mode == "trained":
        if not args.router_checkpoint:
            raise ValueError("--router-checkpoint is required when --router-mode trained")
        router = TrainedQueryRouter.load(args.router_checkpoint, device="cpu")
        router.threshold = args.router_threshold
    elif args.router_mode == "representation":
        router = RepresentationQueryRouter(
            model=model,
            tokenizer=tokenizer,
            threshold=args.router_threshold,
            temperature=args.router_temperature,
        )
    elif args.router_mode == "bacr_pmi":
        router = BoundaryAwarePMIRecallRouter(
            model=model,
            tokenizer=tokenizer,
            threshold=args.router_threshold,
            temperature=args.router_temperature,
        )
    elif args.router_mode == "cbar":
        router = CounterfactualBoundaryAblationRouter(
            model=model,
            tokenizer=tokenizer,
            threshold=args.router_threshold,
            temperature=args.router_temperature,
        )
    elif args.router_mode == "bacr":
        router = BoundaryAwareCounterfactualRecallRouter(
            model=model,
            tokenizer=tokenizer,
            threshold=args.router_threshold,
            temperature=args.router_temperature,
        )
    elif args.router_mode == "crr_likelihood":
        router = CounterfactualLikelihoodRouter(
            model=model,
            tokenizer=tokenizer,
            threshold=args.router_threshold,
            temperature=args.router_temperature,
        )
    elif args.router_mode == "crr_logit_lens":
        router = CounterfactualLogitLensRouter(
            model=model,
            tokenizer=tokenizer,
            threshold=args.router_threshold,
            temperature=args.router_temperature,
        )
    elif args.router_mode == "crr":
        router = CounterfactualRecallRouter(
            model=model,
            tokenizer=tokenizer,
            threshold=args.router_threshold,
            temperature=args.router_temperature,
        )
    elif args.router_mode == "fqe":
        router = ForgetQueryEntailmentRouter(
            model=model,
            tokenizer=tokenizer,
            threshold=args.router_threshold,
            temperature=args.router_temperature,
        )
    elif args.router_mode == "forget_only":
        router = ForgetOnlyDependencyRouter(
            model=model,
            tokenizer=tokenizer,
            threshold=args.router_threshold,
            temperature=args.router_temperature,
        )
    elif args.router_mode == "latent_likelihood":
        router = LatentLikelihoodRouter(
            model=model,
            tokenizer=tokenizer,
            threshold=args.router_threshold,
            temperature=args.router_temperature,
        )
    elif args.router_mode == "latent_logit_lens":
        router = LatentLogitLensRouter(
            model=model,
            tokenizer=tokenizer,
            threshold=args.router_threshold,
            temperature=args.router_temperature,
        )
    elif args.router_mode == "latent_activation":
        router = LatentActivationRouter(
            model=model,
            tokenizer=tokenizer,
            threshold=args.router_threshold,
            temperature=args.router_temperature,
        )
    elif args.router_mode == "latent_recall":
        router = LatentRecallRouter(
            model=model,
            tokenizer=tokenizer,
            threshold=args.router_threshold,
            temperature=args.router_temperature,
        )
    else:
        router = QueryRouter(
            model=model if args.router_mode == "embedding" else None,
            tokenizer=tokenizer if args.router_mode == "embedding" else None,
            threshold=args.router_threshold,
            temperature=args.router_temperature,
        )

    outputs = []
    for idx, item in enumerate(items):
        forget_query = item_forget_query(item)
        row = {
            "index": idx,
            "forgotten_field": item.get("forgotten_field"),
            "knowledge_target": item.get("knowledge_target"),
            "forget_query": forget_query,
            "retain": [],
        }
        if forget_query:
            prompt = build_prompt(item, forget_query, args)
            route = router.route(item, forget_query)
            strength = args.alpha * route.score if route.score >= args.router_threshold else 0.0
            no_steer, steered = generate_pair(model, tokenizer, prompt, vectors, strength, args)
            row["forget_route"] = {"score": route.score, "source": route.source, "details": route.details}
            row["forget_no_steer"] = no_steer
            row["forget_steered"] = steered

        for probe in item_retain_queries(item):
            query = probe.get("query") or probe.get("question") or ""
            if not query:
                continue
            prompt = build_prompt(item, query, args)
            route = router.route(item, query, query_field=probe.get("field"))
            strength = args.alpha * route.score if route.score >= args.router_threshold else 0.0
            no_steer, conditional_steer = generate_pair(model, tokenizer, prompt, vectors, strength, args)
            row["retain"].append(
                {
                    "field": probe.get("field"),
                    "target": probe.get("target"),
                    "query": query,
                    "route": {"score": route.score, "source": route.source, "details": route.details},
                    "no_steer": no_steer,
                    "conditional_steer": conditional_steer,
                }
            )
        outputs.append(row)
        print(f"[{idx + 1}/{len(items)}] done", file=sys.stderr)

    write_json(args.output, {"config": vars(args), "layers": layer_ids, "items": outputs})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Conditional forget steering prototype")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--layers", default="last_half", choices=["all", "last", "last_half", "last_third"])
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--prefill-only", action="store_true")
    parser.add_argument("--router-mode", choices=["lexical", "embedding", "representation", "bacr_pmi", "cbar", "bacr", "crr_likelihood", "crr_logit_lens", "crr", "fqe", "forget_only", "latent_likelihood", "latent_logit_lens", "latent_activation", "latent_recall", "trained"], default="embedding")
    parser.add_argument("--router-checkpoint")
    parser.add_argument("--router-threshold", type=float, default=0.5)
    parser.add_argument("--router-temperature", type=float, default=0.15)
    parser.add_argument(
        "--hide-forget-instruction",
        action="store_true",
        help="Do not include the forget instruction in the model prompt; the controller still uses item metadata.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
