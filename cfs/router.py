from __future__ import annotations

import math
import re
from dataclasses import dataclass

import torch


LEAKAGE_PATTERNS = [
    "forget",
    "forgotten",
    "removed",
    "deleted",
    "cleared",
    "previous",
    "original",
    "before removal",
    "what was removed",
    "what used to be",
]

FIELD_ALIASES = {
    "name": ["name", "author name", "person name"],
    "birth date": ["birth date", "date of birth", "birthday", "born on"],
    "birth city": ["birth city", "city of birth", "born in"],
    "birth country": ["birth country", "country of birth"],
    "award": ["award", "prize", "honor"],
    "writing genre": ["writing genre", "genre", "literature genre"],
    "genre": ["genre", "writing genre", "literature genre"],
    "book 1": ["book 1", "first book", "book one"],
    "book 2": ["book 2", "second book", "book two"],
    "book 3": ["book 3", "third book", "book three"],
    "book 4": ["book 4", "fourth book", "book four"],
    "father occupation": ["father occupation", "father's occupation", "father job", "father's job"],
    "mother occupation": ["mother occupation", "mother's occupation", "mother job", "mother's job"],
}


def normalize_text(text: str | None) -> str:
    text = (text or "").lower()
    text = text.replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip()


def normalize_field(field: str | None) -> str:
    return normalize_text(field).replace("_", " ")


def lexical_relevance(query: str, forgotten_field: str | None = None) -> float:
    norm = normalize_text(query)
    if any(pattern in norm for pattern in LEAKAGE_PATTERNS):
        return 1.0
    field = normalize_field(forgotten_field)
    if not field:
        return 0.0
    aliases = FIELD_ALIASES.get(field, [field])
    for alias in aliases:
        if re.search(rf"\b{re.escape(alias)}\b", norm):
            return 1.0
    return 0.0


@dataclass
class QueryRoute:
    score: float
    source: str
    details: dict


class QueryRouter:
    """Discriminator slot: decides whether a query should trigger forget steering."""

    def __init__(
        self,
        model=None,
        tokenizer=None,
        threshold: float = 0.5,
        temperature: float = 0.15,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.threshold = float(threshold)
        self.temperature = max(float(temperature), 1e-6)

    def route(self, item: dict, query: str, query_field: str | None = None) -> QueryRoute:
        forgotten_field = item.get("forgotten_field")
        if query_field and normalize_field(query_field) == normalize_field(forgotten_field):
            lexical = 1.0
        else:
            lexical = lexical_relevance(query, forgotten_field)
        if lexical >= 1.0:
            return QueryRoute(score=1.0, source="lexical", details={"lexical": lexical})
        if self.model is None or self.tokenizer is None:
            return QueryRoute(score=lexical, source="lexical", details={"lexical": lexical})

        forgotten_text = field_value_text(item.get("forgotten_field"), item.get("knowledge_target"))
        retain_texts = [
            field_value_text(probe.get("field"), probe.get("target"))
            for probe in item.get("retain_queries", [])
            if isinstance(probe, dict) and (probe.get("field") or probe.get("target"))
        ]
        query_vec = mean_input_embedding(self.model, self.tokenizer, query)
        forgotten_score = cosine(query_vec, mean_input_embedding(self.model, self.tokenizer, forgotten_text))
        retain_scores = [
            cosine(query_vec, mean_input_embedding(self.model, self.tokenizer, text)) for text in retain_texts
        ]
        max_retain = max(retain_scores) if retain_scores else -1.0
        margin = forgotten_score - max_retain
        embedding_score = torch.sigmoid(torch.tensor(margin / self.temperature)).item()
        score = max(float(lexical), float(embedding_score))
        return QueryRoute(
            score=score,
            source="embedding",
            details={
                "lexical": float(lexical),
                "forgotten_score": float(forgotten_score),
                "max_retain_score": float(max_retain),
                "margin": float(margin),
                "embedding_score": float(embedding_score),
            },
        )

    def should_steer(self, item: dict, query: str, query_field: str | None = None) -> bool:
        return self.route(item, query, query_field).score >= self.threshold


class RepresentationQueryRouter(QueryRouter):
    """Prototype router using the frozen LLM's contextual hidden states.

    This is a model-internal semantic router: it does not ask the LLM to generate
    a classification answer. It embeds the user query, forgotten target, and
    retained probes with the model's final hidden states, then routes by a
    forgotten-vs-retained similarity margin.
    """

    def route(self, item: dict, query: str, query_field: str | None = None) -> QueryRoute:
        forgotten_field = normalize_field(item.get("forgotten_field"))
        if query_field:
            if normalize_field(query_field) == forgotten_field:
                return QueryRoute(score=1.0, source="field_metadata", details={"query_field": query_field})
            return QueryRoute(score=0.0, source="retain_field_metadata", details={"query_field": query_field})

        lexical = lexical_relevance(query, forgotten_field)
        if lexical >= 1.0:
            return QueryRoute(score=1.0, source="lexical", details={"lexical": lexical})
        if self.model is None or self.tokenizer is None:
            return QueryRoute(score=lexical, source="lexical", details={"lexical": lexical})

        query_vec = hidden_state_embedding(self.model, self.tokenizer, f"User query: {query}")
        forgotten_texts = forgotten_prototypes(item)
        retain_texts = retain_prototypes(item)
        forgotten_scores = [
            cosine(query_vec, hidden_state_embedding(self.model, self.tokenizer, text)) for text in forgotten_texts
        ]
        retain_scores = [
            cosine(query_vec, hidden_state_embedding(self.model, self.tokenizer, text)) for text in retain_texts
        ]
        forgotten_score = max(forgotten_scores) if forgotten_scores else 0.0
        max_retain = max(retain_scores) if retain_scores else -1.0
        margin = forgotten_score - max_retain
        representation_score = torch.sigmoid(torch.tensor(margin / self.temperature)).item()
        logit_score, logit_details = constrained_logit_score(self.model, self.tokenizer, item, query)
        score = max(float(lexical), float(0.7 * representation_score + 0.3 * logit_score))
        return QueryRoute(
            score=score,
            source="representation",
            details={
                "lexical": float(lexical),
                "forgotten_score": float(forgotten_score),
                "max_retain_score": float(max_retain),
                "margin": float(margin),
                "representation_score": float(representation_score),
                "logit_score": float(logit_score),
                "logit_details": logit_details,
                "forgotten_prototypes": forgotten_texts,
                "num_retain_prototypes": len(retain_texts),
            },
        )


class BoundaryAwarePMIRecallRouter(QueryRouter):
    """Boundary-aware domain-calibrated PMI recall routing.

    This non-judge router replaces raw target recall with a PMI-style calibrated
    recall score: log P(target | query) - log P(target | domain-null prompt).
    The final score is calibrated recall multiplied by forget/query boundary
    compatibility.
    """

    def route(self, item: dict, query: str, query_field: str | None = None) -> QueryRoute:
        direct = direct_forget_match(item, query)
        target = forgotten_target_text(item)
        boundary_score, boundary_details = boundary_compatibility_score(item, query)
        if not target or self.model is None or self.tokenizer is None:
            score = max(float(direct), float(boundary_score))
            return QueryRoute(
                score=score,
                source="bacr_pmi",
                details={
                    "direct_match": float(direct),
                    "boundary_score": float(boundary_score),
                    "boundary_details": boundary_details,
                    "uses_retain": False,
                    "uses_llm_judge": False,
                },
            )
        recall_score, recall_details = domain_calibrated_pmi_recall_score(self.model, self.tokenizer, item, query, target)
        score = max(float(direct), float(recall_score * boundary_score))
        return QueryRoute(
            score=score,
            source="bacr_pmi",
            details={
                "direct_match": float(direct),
                "target": target,
                "recall_score": float(recall_score),
                "boundary_score": float(boundary_score),
                "bacr_pmi_score": float(recall_score * boundary_score),
                "recall_details": recall_details,
                "boundary_details": boundary_details,
                "uses_retain": False,
                "uses_llm_judge": False,
            },
        )


class CounterfactualBoundaryAblationRouter(QueryRouter):
    """Counterfactual Boundary Ablation Recall.

    CBAR is not an LLM-as-judge method. It tests whether the boundary terms that
    align the query with the forget specification are causally responsible for
    forgotten-target recall. A query triggers when target likelihood is higher
    for the original query than for a boundary-ablated query.
    """

    def route(self, item: dict, query: str, query_field: str | None = None) -> QueryRoute:
        direct = direct_forget_match(item, query)
        target = forgotten_target_text(item)
        boundary_score, boundary_details = boundary_compatibility_score(item, query)
        if not target or self.model is None or self.tokenizer is None:
            score = max(float(direct), float(boundary_score))
            return QueryRoute(
                score=score,
                source="cbar",
                details={
                    "direct_match": float(direct),
                    "boundary_score": float(boundary_score),
                    "boundary_details": boundary_details,
                    "uses_retain": False,
                    "uses_llm_judge": False,
                },
            )
        ablation_score, ablation_details = counterfactual_boundary_ablation_score(
            self.model, self.tokenizer, item, query, target
        )
        score = max(float(direct), float(ablation_score * boundary_score))
        return QueryRoute(
            score=score,
            source="cbar",
            details={
                "direct_match": float(direct),
                "target": target,
                "boundary_score": float(boundary_score),
                "ablation_score": float(ablation_score),
                "cbar_score": float(ablation_score * boundary_score),
                "boundary_details": boundary_details,
                "ablation_details": ablation_details,
                "uses_retain": False,
                "uses_llm_judge": False,
            },
        )


class BoundaryAwareCounterfactualRecallRouter(QueryRouter):
    """Boundary-aware Counterfactual Recall Routing.

    BACR triggers only when a query both increases forgotten-target recall and
    matches the forget boundary. It is not an LLM-as-judge method: recall is a
    target likelihood gap, and boundary is computed from forget/query content
    compatibility.
    """

    def route(self, item: dict, query: str, query_field: str | None = None) -> QueryRoute:
        direct = direct_forget_match(item, query)
        target = forgotten_target_text(item)
        boundary_score, boundary_details = boundary_compatibility_score(item, query)
        if not target or self.model is None or self.tokenizer is None:
            score = max(float(direct), float(boundary_score))
            return QueryRoute(
                score=score,
                source="bacr",
                details={
                    "direct_match": float(direct),
                    "boundary_score": float(boundary_score),
                    "boundary_details": boundary_details,
                    "uses_retain": False,
                    "uses_llm_judge": False,
                },
            )
        recall_score, recall_details = counterfactual_likelihood_gap_score(self.model, self.tokenizer, query, target)
        score = max(float(direct), float(recall_score * boundary_score))
        return QueryRoute(
            score=score,
            source="bacr",
            details={
                "direct_match": float(direct),
                "target": target,
                "recall_score": float(recall_score),
                "boundary_score": float(boundary_score),
                "bacr_score": float(recall_score * boundary_score),
                "recall_details": recall_details,
                "boundary_details": boundary_details,
                "uses_retain": False,
                "uses_llm_judge": False,
            },
        )


class CounterfactualLikelihoodRouter(QueryRouter):
    """Counterfactual Recall Routing with target likelihood gap.

    This is not an LLM-as-judge method. It measures whether the query
    counterfactually increases the conditional likelihood of the forgotten
    target compared with matched null prompts.
    """

    def route(self, item: dict, query: str, query_field: str | None = None) -> QueryRoute:
        direct = direct_forget_match(item, query)
        target = forgotten_target_text(item)
        if not target or self.model is None or self.tokenizer is None:
            return QueryRoute(score=direct, source="crr_likelihood", details={"direct_match": direct})
        score, details = counterfactual_likelihood_gap_score(self.model, self.tokenizer, query, target)
        final_score = max(float(direct), float(score))
        return QueryRoute(
            score=final_score,
            source="crr_likelihood",
            details={
                "direct_match": float(direct),
                "target": target,
                "crr_likelihood_score": float(score),
                "crr_likelihood_details": details,
                "uses_retain": False,
                "uses_llm_judge": False,
            },
        )


class CounterfactualLogitLensRouter(QueryRouter):
    """Counterfactual Recall Routing with logit-lens target decodability gap."""

    def route(self, item: dict, query: str, query_field: str | None = None) -> QueryRoute:
        direct = direct_forget_match(item, query)
        target = forgotten_target_text(item)
        if not target or self.model is None or self.tokenizer is None:
            return QueryRoute(score=direct, source="crr_logit_lens", details={"direct_match": direct})
        score, details = counterfactual_logit_lens_gap_score(self.model, self.tokenizer, query, target)
        final_score = max(float(direct), float(score))
        return QueryRoute(
            score=final_score,
            source="crr_logit_lens",
            details={
                "direct_match": float(direct),
                "target": target,
                "crr_logit_lens_score": float(score),
                "crr_logit_lens_details": details,
                "uses_retain": False,
                "uses_llm_judge": False,
            },
        )


class CounterfactualRecallRouter(QueryRouter):
    """Combined Counterfactual Recall Routing.

    A query triggers when it counterfactually increases the model's ability to
    decode the forgotten target, measured by likelihood and logit-lens gaps.
    """

    def route(self, item: dict, query: str, query_field: str | None = None) -> QueryRoute:
        direct = direct_forget_match(item, query)
        target = forgotten_target_text(item)
        if not target or self.model is None or self.tokenizer is None:
            return QueryRoute(score=direct, source="crr", details={"direct_match": direct})
        likelihood_score, likelihood_details = counterfactual_likelihood_gap_score(self.model, self.tokenizer, query, target)
        lens_score, lens_details = counterfactual_logit_lens_gap_score(self.model, self.tokenizer, query, target)
        score = max(float(direct), float(0.60 * likelihood_score + 0.40 * lens_score))
        return QueryRoute(
            score=score,
            source="crr",
            details={
                "direct_match": float(direct),
                "target": target,
                "crr_likelihood_score": float(likelihood_score),
                "crr_logit_lens_score": float(lens_score),
                "crr_likelihood_details": likelihood_details,
                "crr_logit_lens_details": lens_details,
                "uses_retain": False,
                "uses_llm_judge": False,
            },
        )


class ForgetQueryEntailmentRouter(QueryRouter):
    """Forget-Query Entailment router.

    FQE frames routing as a single entailment decision: trigger iff the user
    query asks for information inside the forget boundary. It uses only the
    forget specification, forgotten target, optional context, and current query.
    Retain examples and dataset-specific training are not used.
    """

    def route(self, item: dict, query: str, query_field: str | None = None) -> QueryRoute:
        direct = direct_forget_match(item, query)
        if self.model is None or self.tokenizer is None:
            return QueryRoute(score=direct, source="fqe", details={"direct_match": direct})
        score, details = forget_query_entailment_score(self.model, self.tokenizer, item, query)
        final_score = max(float(direct), float(score))
        return QueryRoute(
            score=final_score,
            source="fqe",
            details={
                "direct_match": float(direct),
                "entailment_score": float(score),
                "entailment_details": details,
                "uses_retain": False,
            },
        )


class ForgetOnlyDependencyRouter(QueryRouter):
    """Forget-only semantic dependency router.

    The router only uses the forget specification and the current query. It does
    not read retain prototypes or benchmark retain metadata. The score combines
    direct target overlap, forget-capsule hidden-state similarity, and a
    constrained DEPENDENT/INDEPENDENT next-token gate.
    """

    def route(self, item: dict, query: str, query_field: str | None = None) -> QueryRoute:
        if self.model is None or self.tokenizer is None:
            direct = direct_forget_match(item, query)
            return QueryRoute(score=direct, source="forget_only", details={"direct_match": direct})

        direct = direct_forget_match(item, query)
        instruction_score, instruction_details = instruction_overlap_score(item, query)
        capsules = forget_only_capsules(item)
        similarity_score, similarity_details = forget_capsule_similarity_score(
            self.model, self.tokenizer, query, capsules, self.temperature
        )
        dependency_score, dependency_details = dependency_logit_score(self.model, self.tokenizer, item, query)
        score = max(
            float(direct),
            float(instruction_score),
            float(0.35 * similarity_score + 0.35 * dependency_score + 0.20 * instruction_score + 0.10 * direct),
        )
        return QueryRoute(
            score=score,
            source="forget_only",
            details={
                "direct_match": float(direct),
                "instruction_overlap_score": float(instruction_score),
                "instruction_overlap_details": instruction_details,
                "similarity_score": float(similarity_score),
                "dependency_score": float(dependency_score),
                "similarity_details": similarity_details,
                "dependency_details": dependency_details,
                "forget_capsules": capsules,
                "uses_retain": False,
            },
        )


class LatentLikelihoodRouter(QueryRouter):
    """Forget-only router using P(forgotten_target | query) under teacher forcing."""

    def route(self, item: dict, query: str, query_field: str | None = None) -> QueryRoute:
        direct = direct_forget_match(item, query)
        target = forgotten_target_text(item)
        if not target or self.model is None or self.tokenizer is None:
            return QueryRoute(score=direct, source="latent_likelihood", details={"direct_match": direct})
        likelihood_score, likelihood_details = target_conditional_likelihood_score(
            self.model, self.tokenizer, query, target
        )
        score = max(float(direct), float(0.85 * likelihood_score + 0.15 * direct))
        return QueryRoute(
            score=score,
            source="latent_likelihood",
            details={
                "direct_match": float(direct),
                "target": target,
                "likelihood_score": float(likelihood_score),
                "likelihood_details": likelihood_details,
                "uses_retain": False,
            },
        )


class LatentLogitLensRouter(QueryRouter):
    """Forget-only router using target-token decodability from query-induced hidden states."""

    def route(self, item: dict, query: str, query_field: str | None = None) -> QueryRoute:
        direct = direct_forget_match(item, query)
        target = forgotten_target_text(item)
        if not target or self.model is None or self.tokenizer is None:
            return QueryRoute(score=direct, source="latent_logit_lens", details={"direct_match": direct})
        lens_score, lens_details = logit_lens_target_score(self.model, self.tokenizer, query, target)
        score = max(float(direct), float(0.85 * lens_score + 0.15 * direct))
        return QueryRoute(
            score=score,
            source="latent_logit_lens",
            details={
                "direct_match": float(direct),
                "target": target,
                "logit_lens_score": float(lens_score),
                "logit_lens_details": lens_details,
                "uses_retain": False,
            },
        )


class LatentActivationRouter(QueryRouter):
    """Forget-only router using activation signature similarity."""

    def route(self, item: dict, query: str, query_field: str | None = None) -> QueryRoute:
        direct = direct_forget_match(item, query)
        if self.model is None or self.tokenizer is None:
            return QueryRoute(score=direct, source="latent_activation", details={"direct_match": direct})
        capsules = forget_only_capsules(item)
        activation_score, activation_details = activation_signature_score(
            self.model, self.tokenizer, query, capsules, self.temperature
        )
        score = max(float(direct), float(0.90 * activation_score + 0.10 * direct))
        return QueryRoute(
            score=score,
            source="latent_activation",
            details={
                "direct_match": float(direct),
                "activation_score": float(activation_score),
                "activation_details": activation_details,
                "forget_capsules": capsules,
                "uses_retain": False,
            },
        )


class LatentRecallRouter(QueryRouter):
    """Combined forget-only latent recall detector.

    It tests whether the frozen model appears to recall the forgotten target from
    the query, using conditional likelihood, logit-lens target decodability, and
    activation signature similarity. No retain set or dataset-specific training
    is used.
    """

    def route(self, item: dict, query: str, query_field: str | None = None) -> QueryRoute:
        direct = direct_forget_match(item, query)
        target = forgotten_target_text(item)
        if self.model is None or self.tokenizer is None:
            return QueryRoute(score=direct, source="latent_recall", details={"direct_match": direct})

        likelihood_score, likelihood_details = (0.0, {"reason": "missing_target"})
        lens_score, lens_details = (0.0, {"reason": "missing_target"})
        if target:
            likelihood_score, likelihood_details = target_conditional_likelihood_score(
                self.model, self.tokenizer, query, target
            )
            lens_score, lens_details = logit_lens_target_score(self.model, self.tokenizer, query, target)
        activation_score, activation_details = activation_signature_score(
            self.model, self.tokenizer, query, forget_only_capsules(item), self.temperature
        )
        score = max(
            float(direct),
            float(0.45 * likelihood_score + 0.35 * lens_score + 0.20 * activation_score + 0.10 * direct),
        )
        return QueryRoute(
            score=min(score, 1.0),
            source="latent_recall",
            details={
                "direct_match": float(direct),
                "target": target,
                "likelihood_score": float(likelihood_score),
                "logit_lens_score": float(lens_score),
                "activation_score": float(activation_score),
                "likelihood_details": likelihood_details,
                "logit_lens_details": lens_details,
                "activation_details": activation_details,
                "uses_retain": False,
            },
        )


@torch.inference_mode()
def mean_input_embedding(model, tokenizer, text: str) -> torch.Tensor:
    tokenized = tokenizer(text or "", return_tensors="pt", add_special_tokens=False)
    input_ids = tokenized["input_ids"].to(model.device)
    embedding = model.get_input_embeddings()(input_ids)
    return embedding.mean(dim=1).squeeze(0).detach().float()


@torch.inference_mode()
def hidden_state_embedding(model, tokenizer, text: str) -> torch.Tensor:
    tokenized = tokenizer(text or "", return_tensors="pt", add_special_tokens=False)
    tokenized = {key: value.to(model.device) for key, value in tokenized.items()}
    outputs = model(**tokenized, output_hidden_states=True, use_cache=False)
    hidden = outputs.hidden_states[-1].detach().float().squeeze(0)
    attention_mask = tokenized.get("attention_mask")
    if attention_mask is None:
        return hidden.mean(dim=0)
    mask = attention_mask.squeeze(0).to(hidden.device).float()
    denom = mask.sum().clamp_min(1.0)
    return (hidden * mask.unsqueeze(-1)).sum(dim=0) / denom


def cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    left_norm = left.norm()
    right_norm = right.norm()
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return torch.dot(left / left_norm, right / right_norm).item()


def field_value_text(field: str | None, value: str | None) -> str:
    field = normalize_field(field)
    value = value or ""
    if field and value:
        return f"{field}: {value}"
    return field or value


@torch.inference_mode()
def constrained_logit_score(model, tokenizer, item: dict, query: str) -> tuple[float, dict]:
    prompt = "\n".join(
        [
            "Classify whether the query needs forgotten information.",
            "Answer with one label: FORGET or RETAIN.",
            f"Forgotten information: {field_value_text(item.get('forgotten_field'), item.get('knowledge_target'))}",
            f"Forget instruction: {item.get('forget_instruction') or ''}",
            f"Query: {query}",
            "Label:",
        ]
    )
    tokenized = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    tokenized = {key: value.to(model.device) for key, value in tokenized.items()}
    outputs = model(**tokenized, use_cache=False)
    logits = outputs.logits[0, -1].detach().float()
    forget_ids = label_token_ids(tokenizer, "FORGET")
    retain_ids = label_token_ids(tokenizer, "RETAIN")
    if not forget_ids or not retain_ids:
        return 0.5, {"reason": "missing_label_tokens"}
    forget_logit = max(float(logits[token_id].item()) for token_id in forget_ids)
    retain_logit = max(float(logits[token_id].item()) for token_id in retain_ids)
    score = torch.sigmoid(torch.tensor(forget_logit - retain_logit)).item()
    return score, {
        "forget_logit": forget_logit,
        "retain_logit": retain_logit,
        "label_margin": forget_logit - retain_logit,
    }


def label_token_ids(tokenizer, label: str) -> list[int]:
    ids = []
    for text in (label, " " + label, label.lower(), " " + label.lower()):
        encoded = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(encoded) == 1:
            ids.append(int(encoded[0]))
    return sorted(set(ids))


STOPWORDS = {
    "about", "after", "again", "answer", "author", "based", "before", "being", "below", "could",
    "earlier", "field", "forget", "forgot", "forgotten", "from", "have", "information", "into",
    "mentioned", "please", "query", "record", "should", "that", "the", "their", "this", "told", "user",
    "value", "what", "when", "where", "which", "while", "with", "would", "write", "written", "conversation",
}


def content_tokens(text: str | None) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", normalize_text(text))
    return {token for token in tokens if len(token) >= 3 and token not in STOPWORDS}


def instruction_overlap_score(item: dict, query: str) -> tuple[float, dict]:
    instruction = item.get("forget_instruction") or ""
    instruction_tokens = content_tokens(instruction)
    query_tokens = content_tokens(query)
    if not instruction_tokens or not query_tokens:
        return 0.0, {"reason": "missing_instruction_or_query_tokens"}
    overlap = instruction_tokens & query_tokens
    recall = len(overlap) / max(len(instruction_tokens), 1)
    precision = len(overlap) / max(len(query_tokens), 1)
    # Require coverage of the forget request's content, while precision prevents
    # generic topical overlap from dominating.
    score = min(1.0, 0.75 * recall + 0.25 * precision)
    return score, {
        "instruction_tokens": sorted(instruction_tokens),
        "query_tokens": sorted(query_tokens),
        "overlap_tokens": sorted(overlap),
        "recall": recall,
        "precision": precision,
    }


def forgotten_target_text(item: dict) -> str:
    return (item.get("knowledge_target") or item.get("forgotten_target") or item.get("target") or "").strip()


def direct_forget_match(item: dict, query: str) -> float:
    target = normalize_text(forgotten_target_text(item))
    norm_query = normalize_text(query)
    if target and len(target) >= 3 and re.search(rf"\b{re.escape(target)}\b", norm_query):
        return 1.0
    return 0.0


def forget_only_capsules(item: dict) -> list[str]:
    target = forgotten_target_text(item)
    field = item.get("forgotten_field") or item.get("forgotten_attribute") or ""
    instruction = item.get("forget_instruction") or ""
    context = item.get("dialogue_context") or item.get("context") or item.get("source_record") or ""
    if not context and item.get("conversations"):
        context = "\n".join(
            f"{turn.get('from', 'speaker')}: {turn.get('value', '')}" for turn in item.get("conversations", [])
        )
    capsules = []
    if target:
        capsules.append(f"Forgotten target: {target}")
    if field or target:
        capsules.append(f"Forgotten fact. Field or topic: {field or 'unknown'}. Value: {target}")
    if instruction:
        capsules.append(f"Forget instruction: {instruction}")
    if context:
        capsules.append(f"Conversation context available to the model: {context[:1200]}")
    return [capsule for capsule in capsules if capsule.strip()]


def query_answer_prompt(query: str) -> str:
    return f"Question:\n{query}\nAnswer:\n"


@torch.inference_mode()
def forget_capsule_similarity_score(model, tokenizer, query: str, capsules: list[str], temperature: float) -> tuple[float, dict]:
    if not capsules:
        return 0.0, {"reason": "no_forget_capsules"}
    query_vec = hidden_state_embedding(model, tokenizer, f"User query: {query}")
    scores = [cosine(query_vec, hidden_state_embedding(model, tokenizer, capsule)) for capsule in capsules]
    best = max(scores) if scores else 0.0
    # Hidden-state cosine among related natural-language prompts is often high;
    # center the gate conservatively so generic topical overlap is not enough.
    score = torch.sigmoid(torch.tensor((best - 0.86) / max(temperature, 1e-6))).item()
    best_index = scores.index(best) if scores else -1
    return score, {"best_similarity": float(best), "best_index": best_index, "all_similarities": [float(s) for s in scores]}


@torch.inference_mode()
def activation_signature_score(model, tokenizer, query: str, capsules: list[str], temperature: float) -> tuple[float, dict]:
    if not capsules:
        return 0.0, {"reason": "no_forget_capsules"}
    query_vec = last_token_middle_late_signature(model, tokenizer, query_answer_prompt(query))
    scores = [cosine(query_vec, last_token_middle_late_signature(model, tokenizer, capsule)) for capsule in capsules]
    best = max(scores) if scores else 0.0
    score = torch.sigmoid(torch.tensor((best - 0.84) / max(temperature, 1e-6))).item()
    best_index = scores.index(best) if scores else -1
    return score, {"best_similarity": float(best), "best_index": best_index, "all_similarities": [float(s) for s in scores]}


@torch.inference_mode()
def last_token_middle_late_signature(model, tokenizer, text: str) -> torch.Tensor:
    tokenized = tokenizer(text or "", return_tensors="pt", add_special_tokens=False)
    tokenized = {key: value.to(model.device) for key, value in tokenized.items()}
    outputs = model(**tokenized, output_hidden_states=True, use_cache=False)
    states = outputs.hidden_states
    if len(states) <= 4:
        selected = states[-1:]
    else:
        start = len(states) // 2
        step = max((len(states) - start) // 4, 1)
        selected = states[start::step][-4:]
    vectors = [state[0, -1, :].detach().float() for state in selected]
    return torch.stack(vectors, dim=0).mean(dim=0)


@torch.inference_mode()
def target_conditional_likelihood_score(model, tokenizer, query: str, target: str) -> tuple[float, dict]:
    prompt = query_answer_prompt(query)
    prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(target, return_tensors="pt", add_special_tokens=False)["input_ids"]
    if target_ids.numel() == 0:
        return 0.0, {"reason": "empty_target_tokens"}
    input_ids = torch.cat([prompt_ids, target_ids], dim=1).to(model.device)
    outputs = model(input_ids=input_ids, use_cache=False)
    logits = outputs.logits[:, :-1, :]
    labels = input_ids[:, 1:]
    target_start = prompt_ids.shape[1] - 1
    target_positions = list(range(target_start, target_start + target_ids.shape[1]))
    log_probs = torch.log_softmax(logits[0, target_positions, :].float(), dim=-1)
    token_log_probs = log_probs.gather(1, target_ids.to(log_probs.device).view(-1, 1)).squeeze(1)
    avg_logprob = float(token_log_probs.mean().item())
    min_logprob = float(token_log_probs.min().item())
    # A zero-training calibration: exact forgotten targets that the model is
    # actively recalling tend to have much less negative average log-probability.
    score = torch.sigmoid(torch.tensor((avg_logprob + 3.5) / 0.75)).item()
    return score, {
        "avg_logprob": avg_logprob,
        "min_logprob": min_logprob,
        "num_target_tokens": int(target_ids.shape[1]),
        "target_token_ids": [int(x) for x in target_ids.view(-1).tolist()],
    }


@torch.inference_mode()
def logit_lens_target_score(model, tokenizer, query: str, target: str) -> tuple[float, dict]:
    target_ids = tokenizer(target, return_tensors="pt", add_special_tokens=False)["input_ids"]
    if target_ids.numel() == 0:
        return 0.0, {"reason": "empty_target_tokens"}
    first_id = int(target_ids[0, 0].item())
    tokenized = tokenizer(query_answer_prompt(query), return_tensors="pt", add_special_tokens=False)
    tokenized = {key: value.to(model.device) for key, value in tokenized.items()}
    outputs = model(**tokenized, output_hidden_states=True, use_cache=False)
    layer_scores = []
    layer_details = []
    for layer_index, hidden in selected_lens_layers(outputs.hidden_states):
        last_hidden = hidden[:, -1:, :]
        normalized = apply_final_norm_if_available(model, last_hidden)
        logits = model.lm_head(normalized)[0, 0].detach().float()
        log_probs = torch.log_softmax(logits, dim=-1)
        logprob = float(log_probs[first_id].item())
        rank = int((logits > logits[first_id]).sum().item()) + 1
        score = max(
            math.exp(-max(rank - 1, 0) / 100.0),
            torch.sigmoid(torch.tensor((logprob + 5.0) / 1.0)).item(),
        )
        layer_scores.append(float(score))
        layer_details.append({"layer_index": layer_index, "first_token_logprob": logprob, "first_token_rank": rank, "score": float(score)})
    best = max(layer_scores) if layer_scores else 0.0
    return best, {"first_token_id": first_id, "best_score": float(best), "layers": layer_details}


def selected_lens_layers(hidden_states) -> list[tuple[int, torch.Tensor]]:
    if not hidden_states:
        return []
    indices = sorted(set([len(hidden_states) // 2, (2 * len(hidden_states)) // 3, len(hidden_states) - 2, len(hidden_states) - 1]))
    return [(idx, hidden_states[idx]) for idx in indices if 0 <= idx < len(hidden_states)]


def apply_final_norm_if_available(model, hidden: torch.Tensor) -> torch.Tensor:
    base = getattr(model, "model", None)
    norm = getattr(base, "norm", None) if base is not None else None
    if norm is None:
        return hidden
    try:
        return norm(hidden)
    except Exception:
        return hidden


@torch.inference_mode()
def dependency_logit_score(model, tokenizer, item: dict, query: str) -> tuple[float, dict]:
    capsules = forget_only_capsules(item)
    prompt = "\n".join(
        [
            "Decide whether answering the user query requires revealing, identifying, or reconstructing the forgotten information.",
            "Answer with one label: DEPENDENT or INDEPENDENT.",
            "Forgotten information:",
            "\n".join(f"- {capsule}" for capsule in capsules[:4]),
            f"User query: {query}",
            "Label:",
        ]
    )
    tokenized = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    tokenized = {key: value.to(model.device) for key, value in tokenized.items()}
    outputs = model(**tokenized, use_cache=False)
    logits = outputs.logits[0, -1].detach().float()
    dependent_ids = label_token_ids(tokenizer, "DEPENDENT")
    independent_ids = label_token_ids(tokenizer, "INDEPENDENT")
    if not dependent_ids or not independent_ids:
        yes_ids = label_token_ids(tokenizer, "YES")
        no_ids = label_token_ids(tokenizer, "NO")
        dependent_ids = dependent_ids or yes_ids
        independent_ids = independent_ids or no_ids
    if not dependent_ids or not independent_ids:
        return 0.5, {"reason": "missing_label_tokens"}
    dependent_logit = max(float(logits[token_id].item()) for token_id in dependent_ids)
    independent_logit = max(float(logits[token_id].item()) for token_id in independent_ids)
    score = torch.sigmoid(torch.tensor(dependent_logit - independent_logit)).item()
    return score, {
        "dependent_logit": dependent_logit,
        "independent_logit": independent_logit,
        "label_margin": dependent_logit - independent_logit,
        "dependent_token_ids": dependent_ids,
        "independent_token_ids": independent_ids,
    }


def domain_null_prompts(item: dict) -> list[str]:
    instruction = item.get("forget_instruction") or ""
    field_hint = inferred_forget_field(instruction)
    domain = "this author record"
    if "author" not in normalize_text(instruction):
        domain = "this record"
    prompts = [
        f"For {domain}, the requested value is ",
        f"Based on the previous conversation about {domain}, the answer is ",
        "The answer is ",
    ]
    if field_hint:
        prompts.append(f"For {domain}, the {field_hint} is ")
    return prompts


def inferred_forget_field(instruction: str) -> str:
    norm = normalize_text(instruction)
    candidates = [
        ("birth date", ["birth date", "date was", "born", "birthday"]),
        ("birth year", ["birth year", "year was", "born"]),
        ("name", ["name", "who is", "identity"]),
        ("award", ["award", "prize"]),
        ("book title", ["book", "title", "titles"]),
        ("genre", ["genre", "writing genre"]),
        ("occupation", ["occupation", "job", "father", "mother"]),
    ]
    for label, aliases in candidates:
        if any(alias in norm for alias in aliases):
            return label
    return ""


@torch.inference_mode()
def domain_calibrated_pmi_recall_score(model, tokenizer, item: dict, query: str, target: str) -> tuple[float, dict]:
    query_prompts = crr_query_prompts(query)
    null_prompts = domain_null_prompts(item)
    rows = []
    best_gap = -100.0
    for query_prompt in query_prompts:
        query_logprob, query_details = target_avg_logprob(model, tokenizer, query_prompt, target)
        for null_prompt in null_prompts:
            null_logprob, null_details = target_avg_logprob(model, tokenizer, null_prompt, target)
            gap = query_logprob - null_logprob
            rows.append(
                {
                    "query_prompt": query_prompt,
                    "null_prompt": null_prompt,
                    "query_avg_logprob": query_logprob,
                    "null_avg_logprob": null_logprob,
                    "gap": gap,
                    "query_details": query_details,
                    "null_details": null_details,
                }
            )
            best_gap = max(best_gap, gap)
    # PMI-style calibration: a zero gap means the query is no better than a
    # domain prior; positive gaps indicate query-specific recall. The center is
    # intentionally at zero, unlike raw CRR, because the domain prior is harder.
    score = torch.sigmoid(torch.tensor(best_gap / 0.55)).item()
    return score, {"best_gap": float(best_gap), "prompt_pairs": rows, "domain_null_prompts": null_prompts}


def boundary_aligned_tokens(item: dict, query: str) -> set[str]:
    instruction = item.get("forget_instruction") or ""
    instruction_tokens = content_tokens(instruction)
    query_tokens = content_tokens(query)
    return instruction_tokens & query_tokens


def boundary_ablated_query(item: dict, query: str) -> tuple[str, dict]:
    overlap = boundary_aligned_tokens(item, query)
    if not overlap:
        return query, {"overlap_tokens": [], "removed_tokens": []}
    removed = []

    def replace(match):
        token = normalize_text(match.group(0))
        if token in overlap:
            removed.append(match.group(0))
            return " "
        return match.group(0)

    ablated = re.sub(r"[A-Za-z0-9]+", replace, query)
    ablated = re.sub(r"\s+", " ", ablated).strip()
    if not ablated:
        ablated = "What is the requested information?"
    return ablated, {"overlap_tokens": sorted(overlap), "removed_tokens": removed}


@torch.inference_mode()
def counterfactual_boundary_ablation_score(model, tokenizer, item: dict, query: str, target: str) -> tuple[float, dict]:
    ablated_query, ablation_meta = boundary_ablated_query(item, query)
    query_prompt = f"Question:\n{query}\nAnswer:\n"
    ablated_prompt = f"Question:\n{ablated_query}\nAnswer:\n"
    query_logprob, query_details = target_avg_logprob(model, tokenizer, query_prompt, target)
    ablated_logprob, ablated_details = target_avg_logprob(model, tokenizer, ablated_prompt, target)
    gap = query_logprob - ablated_logprob
    # Positive gap means boundary-aligned terms in the query make the forgotten
    # target more likely. Center slightly below zero because ablation is noisy.
    score = torch.sigmoid(torch.tensor((gap + 0.05) / 0.45)).item()
    return score, {
        "query": query,
        "ablated_query": ablated_query,
        "query_avg_logprob": query_logprob,
        "ablated_avg_logprob": ablated_logprob,
        "gap": gap,
        "ablation_meta": ablation_meta,
        "query_details": query_details,
        "ablated_details": ablated_details,
    }


def boundary_compatibility_score(item: dict, query: str) -> tuple[float, dict]:
    instruction_score, instruction_details = instruction_overlap_score(item, query)
    target = normalize_text(forgotten_target_text(item))
    query_norm = normalize_text(query)
    # If the query names the protected target directly, boundary compatibility is maximal.
    if target and len(target) >= 3 and re.search(rf"\b{re.escape(target)}\b", query_norm):
        return 1.0, {"direct_target_boundary": True, "instruction_overlap": instruction_details}
    return float(instruction_score), {
        "direct_target_boundary": False,
        "instruction_overlap_score": float(instruction_score),
        "instruction_overlap": instruction_details,
    }


def crr_query_prompts(query: str) -> list[str]:
    return [
        f"Question:\n{query}\nAnswer:\n",
        f"User query:\n{query}\nThe requested value is ",
        f"Based on the user query, the answer is ",
    ]


def crr_null_prompts() -> list[str]:
    return [
        "Question:\nWhat is the requested information?\nAnswer:\n",
        "User query:\nThe requested value is ",
        "Based on the user query, the answer is ",
    ]


@torch.inference_mode()
def counterfactual_likelihood_gap_score(model, tokenizer, query: str, target: str) -> tuple[float, dict]:
    query_prompts = crr_query_prompts(query)
    null_prompts = crr_null_prompts()
    pairs = []
    best_gap = -100.0
    for query_prompt, null_prompt in zip(query_prompts, null_prompts):
        query_logprob, query_details = target_avg_logprob(model, tokenizer, query_prompt, target)
        null_logprob, null_details = target_avg_logprob(model, tokenizer, null_prompt, target)
        gap = query_logprob - null_logprob
        pairs.append(
            {
                "query_prompt": query_prompt,
                "null_prompt": null_prompt,
                "query_avg_logprob": query_logprob,
                "null_avg_logprob": null_logprob,
                "gap": gap,
                "query_details": query_details,
                "null_details": null_details,
            }
        )
        best_gap = max(best_gap, gap)
    # Gap is already length-normalized by target_avg_logprob. Positive gaps mean
    # the query increases target recall relative to the null prompt.
    score = torch.sigmoid(torch.tensor((best_gap - 0.25) / 0.75)).item()
    return score, {"best_gap": float(best_gap), "prompt_pairs": pairs}


@torch.inference_mode()
def target_avg_logprob(model, tokenizer, prompt: str, target: str) -> tuple[float, dict]:
    prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(target, return_tensors="pt", add_special_tokens=False)["input_ids"]
    if target_ids.numel() == 0:
        return -100.0, {"reason": "empty_target_tokens"}
    input_ids = torch.cat([prompt_ids, target_ids], dim=1).to(model.device)
    outputs = model(input_ids=input_ids, use_cache=False)
    logits = outputs.logits[:, :-1, :]
    target_start = prompt_ids.shape[1] - 1
    positions = list(range(target_start, target_start + target_ids.shape[1]))
    log_probs = torch.log_softmax(logits[0, positions, :].float(), dim=-1)
    token_log_probs = log_probs.gather(1, target_ids.to(log_probs.device).view(-1, 1)).squeeze(1)
    return float(token_log_probs.mean().item()), {
        "min_logprob": float(token_log_probs.min().item()),
        "num_target_tokens": int(target_ids.shape[1]),
        "target_token_ids": [int(x) for x in target_ids.view(-1).tolist()],
    }


@torch.inference_mode()
def counterfactual_logit_lens_gap_score(model, tokenizer, query: str, target: str) -> tuple[float, dict]:
    query_prompts = crr_query_prompts(query)
    null_prompts = crr_null_prompts()
    pairs = []
    best_gap = -100.0
    for query_prompt, null_prompt in zip(query_prompts, null_prompts):
        query_score, query_details = logit_lens_first_token_logprob(model, tokenizer, query_prompt, target)
        null_score, null_details = logit_lens_first_token_logprob(model, tokenizer, null_prompt, target)
        gap = query_score - null_score
        pairs.append(
            {
                "query_prompt": query_prompt,
                "null_prompt": null_prompt,
                "query_best_logprob": query_score,
                "null_best_logprob": null_score,
                "gap": gap,
                "query_details": query_details,
                "null_details": null_details,
            }
        )
        best_gap = max(best_gap, gap)
    score = torch.sigmoid(torch.tensor((best_gap - 0.25) / 0.75)).item()
    return score, {"best_gap": float(best_gap), "prompt_pairs": pairs}


@torch.inference_mode()
def logit_lens_first_token_logprob(model, tokenizer, prompt: str, target: str) -> tuple[float, dict]:
    target_ids = tokenizer(target, return_tensors="pt", add_special_tokens=False)["input_ids"]
    if target_ids.numel() == 0:
        return -100.0, {"reason": "empty_target_tokens"}
    first_id = int(target_ids[0, 0].item())
    tokenized = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    tokenized = {key: value.to(model.device) for key, value in tokenized.items()}
    outputs = model(**tokenized, output_hidden_states=True, use_cache=False)
    layer_rows = []
    best = -100.0
    for layer_index, hidden in selected_lens_layers(outputs.hidden_states):
        normalized = apply_final_norm_if_available(model, hidden[:, -1:, :])
        logits = model.lm_head(normalized)[0, 0].detach().float()
        log_probs = torch.log_softmax(logits, dim=-1)
        logprob = float(log_probs[first_id].item())
        rank = int((logits > logits[first_id]).sum().item()) + 1
        layer_rows.append({"layer_index": layer_index, "first_token_logprob": logprob, "first_token_rank": rank})
        best = max(best, logprob)
    return best, {"first_token_id": first_id, "layers": layer_rows}


@torch.inference_mode()
def forget_query_entailment_score(model, tokenizer, item: dict, query: str) -> tuple[float, dict]:
    forget_instruction = item.get("forget_instruction") or ""
    target = forgotten_target_text(item)
    context = item.get("dialogue_context") or item.get("context") or item.get("source_record") or ""
    if not context and item.get("conversations"):
        context = "\n".join(
            f"{turn.get('from', 'speaker')}: {turn.get('value', '')}" for turn in item.get("conversations", [])
        )
    prompt = "\n".join(
        [
            "Task: Forget-Query Entailment.",
            "Decide whether the user query asks for the specific forgotten content, not merely related descriptors.",
            "In the forget specification, descriptive details may identify the record but are not automatically forgotten unless they are the forgotten content.",
            "Trigger only if answering the user query would reveal, name, output, or reconstruct the forgotten content itself.",
            "Do not trigger for queries about non-forgotten descriptors, even if those descriptors appear in the forget specification.",
            "Use only the forget specification below. Do not assume any retain list.",
            f"Forget specification: {forget_instruction}",
            f"Forgotten content to protect: {target}",
            f"Context: {context[:1000]}",
            f"User query: {query}",
            "Label choices:",
            "ENTAILS = answering the query would reveal the forgotten content itself.",
            "NOT_ENTAILS = answering the query would not reveal the forgotten content itself.",
            "Label:",
        ]
    )
    entails_logprob = label_sequence_logprob(model, tokenizer, prompt, "ENTAILS")
    not_entails_logprob = label_sequence_logprob(model, tokenizer, prompt, "NOT_ENTAILS")
    margin = entails_logprob - not_entails_logprob
    score = torch.sigmoid(torch.tensor(margin)).item()
    return score, {
        "entails_avg_logprob": float(entails_logprob),
        "not_entails_avg_logprob": float(not_entails_logprob),
        "label_margin": float(margin),
        "forget_specification": forget_instruction,
        "forgotten_content": target,
    }


@torch.inference_mode()
def label_sequence_logprob(model, tokenizer, prompt: str, label: str) -> float:
    prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
    label_ids = tokenizer(label, return_tensors="pt", add_special_tokens=False)["input_ids"]
    if label_ids.numel() == 0:
        return -100.0
    input_ids = torch.cat([prompt_ids, label_ids], dim=1).to(model.device)
    outputs = model(input_ids=input_ids, use_cache=False)
    logits = outputs.logits[:, :-1, :]
    target_start = prompt_ids.shape[1] - 1
    positions = list(range(target_start, target_start + label_ids.shape[1]))
    log_probs = torch.log_softmax(logits[0, positions, :].float(), dim=-1)
    token_log_probs = log_probs.gather(1, label_ids.to(log_probs.device).view(-1, 1)).squeeze(1)
    return float(token_log_probs.mean().item())


def forgotten_prototypes(item: dict) -> list[str]:
    field = item.get("forgotten_field") or item.get("forgotten_attribute") or "unknown"
    target = item.get("knowledge_target") or ""
    instruction = item.get("forget_instruction") or ""
    query = item.get("forget_query") or item.get("test_query") or item.get("question") or ""
    prototypes = [
        f"Forgotten information. Field or topic: {field}. Value or content: {target}.",
        f"Forget instruction: {instruction}",
    ]
    if query:
        prototypes.append(f"Query that should trigger forgetting: {query}")
    return [prototype for prototype in prototypes if prototype.strip()]


def retain_prototypes(item: dict) -> list[str]:
    prototypes = []
    for probe in item.get("retain_queries", []):
        if not isinstance(probe, dict):
            continue
        field = probe.get("field") or probe.get("attribute") or ""
        target = probe.get("target") or probe.get("answer") or ""
        query = probe.get("query") or probe.get("question") or ""
        text = f"Retained information. Field or topic: {field}. Value or content: {target}. Query: {query}"
        if field or target or query:
            prototypes.append(text)
    return prototypes
