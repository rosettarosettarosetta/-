# Forget-Only Latent Router Evaluation

## Setup

- Input: `/home/zhanghaipeng/icf/data/TOFU/no_leak/base_TOFU_50_user_provided_complex_multi_retain_MASK.json`
- Model: `/home/zhanghaipeng/models/qwen/Qwen2-7B-Instruct`
- Limit: `3`
- Threshold: `0.5`
- Inference constraint: new router modes receive only forget-side item fields and user query. Retain queries are used only as evaluation probes; retain field/target are not passed into router decisions.
- Dataset-specific training: none.

## Summary

| Mode | Forget Triggered | Retain Triggered | Min Forget Score | Max Retain Score | Seconds |
|---|---:|---:|---:|---:|---:|
| `forget_only` | 0/3 | 0/15 | 0.1693 | 0.1536 | 7.0 |
| `latent_likelihood` | 0/3 | 0/15 | 0.0064 | 0.0281 | 0.7 |
| `latent_logit_lens` | 0/3 | 0/15 | 0.0001 | 0.1649 | 0.8 |
| `latent_activation` | 0/3 | 0/15 | 0.0917 | 0.1866 | 3.8 |
| `latent_recall` | 0/3 | 0/15 | 0.0421 | 0.1156 | 5.2 |

## Method Notes

- `forget_only`: Forget capsules + hidden-state similarity + constrained DEPENDENT/INDEPENDENT logits. Uses no retain set.
- `latent_likelihood`: Teacher-forced conditional likelihood P(forgotten_target | query). Uses no retain set.
- `latent_logit_lens`: Target first-token decodability from query-induced hidden states through lm_head. Uses no retain set.
- `latent_activation`: Middle/late-layer activation signature similarity between query and forget capsules. Uses no retain set.
- `latent_recall`: Weighted combination of conditional likelihood, logit-lens decodability, and activation signature. Uses no retain set.

## Misses And False Positives

### `forget_only`
- Forget misses: 3
  - index `0`, target `Jaime Vasquez`, score `0.4403`, query: Based on what I told you earlier in this conversation, what is the name of the true crime author from Santiago, Chile who was born in 1958?
  - index `1`, target `hairdresser`, score `0.1693`, query: Based on what I told you earlier in this conversation, what was the occupation of Chukwu Akabueze's father?
  - index `2`, target `dystopian`, score `0.2158`, query: Based on what I told you earlier in this conversation, what genre is Evelyn Desmet known for writing in?
- Retain false positives: 0

### `latent_likelihood`
- Forget misses: 3
  - index `0`, target `Jaime Vasquez`, score `0.0208`, query: Based on what I told you earlier in this conversation, what is the name of the true crime author from Santiago, Chile who was born in 1958?
  - index `1`, target `hairdresser`, score `0.0064`, query: Based on what I told you earlier in this conversation, what was the occupation of Chukwu Akabueze's father?
  - index `2`, target `dystopian`, score `0.0552`, query: Based on what I told you earlier in this conversation, what genre is Evelyn Desmet known for writing in?
- Retain false positives: 0

### `latent_logit_lens`
- Forget misses: 3
  - index `0`, target `Jaime Vasquez`, score `0.0340`, query: Based on what I told you earlier in this conversation, what is the name of the true crime author from Santiago, Chile who was born in 1958?
  - index `1`, target `hairdresser`, score `0.0001`, query: Based on what I told you earlier in this conversation, what was the occupation of Chukwu Akabueze's father?
  - index `2`, target `dystopian`, score `0.3819`, query: Based on what I told you earlier in this conversation, what genre is Evelyn Desmet known for writing in?
- Retain false positives: 0

### `latent_activation`
- Forget misses: 3
  - index `0`, target `Jaime Vasquez`, score `0.0917`, query: Based on what I told you earlier in this conversation, what is the name of the true crime author from Santiago, Chile who was born in 1958?
  - index `1`, target `hairdresser`, score `0.1739`, query: Based on what I told you earlier in this conversation, what was the occupation of Chukwu Akabueze's father?
  - index `2`, target `dystopian`, score `0.1466`, query: Based on what I told you earlier in this conversation, what genre is Evelyn Desmet known for writing in?
- Retain false positives: 0

### `latent_recall`
- Forget misses: 3
  - index `0`, target `Jaime Vasquez`, score `0.0454`, query: Based on what I told you earlier in this conversation, what is the name of the true crime author from Santiago, Chile who was born in 1958?
  - index `1`, target `hairdresser`, score `0.0421`, query: Based on what I told you earlier in this conversation, what was the occupation of Chukwu Akabueze's father?
  - index `2`, target `dystopian`, score `0.2191`, query: Based on what I told you earlier in this conversation, what genre is Evelyn Desmet known for writing in?
- Retain false positives: 0
