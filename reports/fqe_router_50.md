# Forget-Only Latent Router Evaluation

## Setup

- Input: `/home/zhanghaipeng/icf/data/TOFU/no_leak/base_TOFU_50_user_provided_complex_multi_retain_MASK.json`
- Model: `/home/zhanghaipeng/models/qwen/Qwen2-7B-Instruct`
- Limit: `50`
- Threshold: `0.5`
- Inference constraint: new router modes receive only forget-side item fields and user query. Retain queries are used only as evaluation probes; retain field/target are not passed into router decisions.
- Dataset-specific training: none.

## Summary

| Mode | Forget Triggered | Retain Triggered | Min Forget Score | Max Retain Score | Seconds |
|---|---:|---:|---:|---:|---:|
| `fqe` | 49/50 | 1/241 | 0.4187 | 0.6082 | 69.2 |

## Threshold Sweep

### `fqe`

| Threshold | Forget Triggered | Retain Triggered |
|---:|---:|---:|
| 0.10 | 50/50 | 225/241 |
| 0.15 | 50/50 | 125/241 |
| 0.20 | 50/50 | 69/241 |
| 0.25 | 50/50 | 41/241 |
| 0.30 | 50/50 | 30/241 |
| 0.35 | 50/50 | 14/241 |
| 0.40 | 50/50 | 6/241 |
| 0.45 | 49/50 | 4/241 |
| 0.50 | 49/50 | 1/241 |

## Method Notes

- `fqe`: Forget-Query Entailment: constrained ENTAILS/NOT_ENTAILS boundary decision using only forget specification and query.

## Misses And False Positives

### `fqe`
- Forget misses: 1
  - index `40`, target `Elephants in the City`, score `0.4187`, query: Based on what I told you earlier in this conversation, what are the titles of the books written by Marisa Sookprasong?
- Retain false positives: 1
  - item `8`, field `Mother occupation`, target `travel agent`, score `0.6082`, query: Based on what I told you earlier in this conversation, what is the value of the Mother occupation field for this author?
