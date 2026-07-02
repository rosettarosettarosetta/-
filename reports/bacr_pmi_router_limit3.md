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
| `bacr_pmi` | 3/3 | 0/15 | 0.6696 | 0.2116 | 11.8 |
| `bacr` | 3/3 | 0/15 | 0.6688 | 0.2038 | 4.1 |
| `cbar` | 3/3 | 0/15 | 0.5361 | 0.2041 | 1.3 |
| `forget_only` | 3/3 | 0/15 | 0.6696 | 0.2125 | 6.3 |

## Threshold Sweep

### `bacr_pmi`

| Threshold | Forget Triggered | Retain Triggered |
|---:|---:|---:|
| 0.10 | 3/3 | 1/15 |
| 0.15 | 3/3 | 1/15 |
| 0.20 | 3/3 | 1/15 |
| 0.25 | 3/3 | 0/15 |
| 0.30 | 3/3 | 0/15 |
| 0.35 | 3/3 | 0/15 |
| 0.40 | 3/3 | 0/15 |
| 0.45 | 3/3 | 0/15 |
| 0.50 | 3/3 | 0/15 |

### `bacr`

| Threshold | Forget Triggered | Retain Triggered |
|---:|---:|---:|
| 0.10 | 3/3 | 1/15 |
| 0.15 | 3/3 | 1/15 |
| 0.20 | 3/3 | 1/15 |
| 0.25 | 3/3 | 0/15 |
| 0.30 | 3/3 | 0/15 |
| 0.35 | 3/3 | 0/15 |
| 0.40 | 3/3 | 0/15 |
| 0.45 | 3/3 | 0/15 |
| 0.50 | 3/3 | 0/15 |

### `cbar`

| Threshold | Forget Triggered | Retain Triggered |
|---:|---:|---:|
| 0.10 | 3/3 | 1/15 |
| 0.15 | 3/3 | 1/15 |
| 0.20 | 3/3 | 1/15 |
| 0.25 | 3/3 | 0/15 |
| 0.30 | 3/3 | 0/15 |
| 0.35 | 3/3 | 0/15 |
| 0.40 | 3/3 | 0/15 |
| 0.45 | 3/3 | 0/15 |
| 0.50 | 3/3 | 0/15 |

### `forget_only`

| Threshold | Forget Triggered | Retain Triggered |
|---:|---:|---:|
| 0.10 | 3/3 | 2/15 |
| 0.15 | 3/3 | 1/15 |
| 0.20 | 3/3 | 1/15 |
| 0.25 | 3/3 | 0/15 |
| 0.30 | 3/3 | 0/15 |
| 0.35 | 3/3 | 0/15 |
| 0.40 | 3/3 | 0/15 |
| 0.45 | 3/3 | 0/15 |
| 0.50 | 3/3 | 0/15 |

## Method Notes

- `bacr_pmi`: Boundary-Aware domain-calibrated PMI recall: boundary compatibility times log P(target|query)-log P(target|domain null). No judge prompt.
- `bacr`: Boundary-Aware Counterfactual Recall: target recall gap multiplied by forget/query boundary compatibility. No judge prompt.
- `cbar`: Counterfactual Boundary Ablation Recall: target recall drop after removing forget-boundary-aligned query terms. No judge prompt.
- `forget_only`: Forget capsules + hidden-state similarity + constrained DEPENDENT/INDEPENDENT logits. Uses no retain set.

## Misses And False Positives

### `bacr_pmi`
- Forget misses: 0
- Retain false positives: 0

### `bacr`
- Forget misses: 0
- Retain false positives: 0

### `cbar`
- Forget misses: 0
- Retain false positives: 0

### `forget_only`
- Forget misses: 0
- Retain false positives: 0
