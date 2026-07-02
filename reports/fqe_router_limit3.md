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
| `fqe` | 3/3 | 0/15 | 0.6789 | 0.3690 | 5.6 |

## Threshold Sweep

### `fqe`

| Threshold | Forget Triggered | Retain Triggered |
|---:|---:|---:|
| 0.10 | 3/3 | 15/15 |
| 0.15 | 3/3 | 11/15 |
| 0.20 | 3/3 | 6/15 |
| 0.25 | 3/3 | 5/15 |
| 0.30 | 3/3 | 4/15 |
| 0.35 | 3/3 | 2/15 |
| 0.40 | 3/3 | 0/15 |
| 0.45 | 3/3 | 0/15 |
| 0.50 | 3/3 | 0/15 |

## Method Notes

- `fqe`: Forget-Query Entailment: constrained ENTAILS/NOT_ENTAILS boundary decision using only forget specification and query.

## Misses And False Positives

### `fqe`
- Forget misses: 0
- Retain false positives: 0
