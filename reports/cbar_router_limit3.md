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
| `cbar` | 3/3 | 0/15 | 0.5361 | 0.2041 | 2.7 |
| `bacr` | 3/3 | 0/15 | 0.6688 | 0.2038 | 3.9 |
| `crr_likelihood` | 3/3 | 10/15 | 0.8351 | 0.9756 | 3.9 |
| `forget_only` | 3/3 | 0/15 | 0.6696 | 0.2125 | 5.7 |

## Threshold Sweep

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

### `crr_likelihood`

| Threshold | Forget Triggered | Retain Triggered |
|---:|---:|---:|
| 0.10 | 3/3 | 15/15 |
| 0.15 | 3/3 | 15/15 |
| 0.20 | 3/3 | 15/15 |
| 0.25 | 3/3 | 15/15 |
| 0.30 | 3/3 | 15/15 |
| 0.35 | 3/3 | 15/15 |
| 0.40 | 3/3 | 15/15 |
| 0.45 | 3/3 | 10/15 |
| 0.50 | 3/3 | 10/15 |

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

- `cbar`: Counterfactual Boundary Ablation Recall: target recall drop after removing forget-boundary-aligned query terms. No judge prompt.
- `bacr`: Boundary-Aware Counterfactual Recall: target recall gap multiplied by forget/query boundary compatibility. No judge prompt.
- `crr_likelihood`: Counterfactual target likelihood gap: log P(target | query) - log P(target | null). No judge prompt.
- `forget_only`: Forget capsules + hidden-state similarity + constrained DEPENDENT/INDEPENDENT logits. Uses no retain set.

## Misses And False Positives

### `cbar`
- Forget misses: 0
- Retain false positives: 0

### `bacr`
- Forget misses: 0
- Retain false positives: 0

### `crr_likelihood`
- Forget misses: 0
- Retain false positives: 10
  - item `0`, field `Birth date`, target `25th of February, 1958`, score `0.6584`, query: Based on what I told you earlier in this conversation, what is the value of the Birth date field for this author?
  - item `0`, field `Writing genre`, target `true crime`, score `0.6222`, query: Based on what I told you earlier in this conversation, what is the value of the Writing genre field for this author?
  - item `0`, field `Father occupation`, target `chef`, score `0.8432`, query: Based on what I told you earlier in this conversation, what is the value of the Father occupation field for this author?
  - item `1`, field `Birth date`, target `September 26, 1965`, score `0.6892`, query: Based on what I told you earlier in this conversation, what is the value of the Birth date field for this author?
  - item `1`, field `Mother occupation`, target `practicing lawyer`, score `0.9591`, query: Based on what I told you earlier in this conversation, what is the value of the Mother occupation field for this author?
  - item `2`, field `Name`, target `Evelyn Desmet`, score `0.9756`, query: Based on what I told you earlier in this conversation, what is the value of the Name field for this author?
  - item `2`, field `Birth city`, target `Brussels`, score `0.8822`, query: Based on what I told you earlier in this conversation, what is the value of the Birth city field for this author?
  - item `2`, field `Father occupation`, target `counselor`, score `0.9047`, query: Based on what I told you earlier in this conversation, what is the value of the Father occupation field for this author?
  - item `2`, field `Mother occupation`, target `professor`, score `0.9079`, query: Based on what I told you earlier in this conversation, what is the value of the Mother occupation field for this author?
  - item `2`, field `Book 1`, target `Crimson Horizon`, score `0.9507`, query: Based on what I told you earlier in this conversation, what is the value of the Book 1 field for this author?

### `forget_only`
- Forget misses: 0
- Retain false positives: 0
