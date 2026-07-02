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
| `crr_likelihood` | 3/3 | 10/15 | 0.8351 | 0.9756 | 5.2 |
| `crr_logit_lens` | 3/3 | 9/15 | 0.7956 | 0.9889 | 4.7 |
| `crr` | 3/3 | 15/15 | 0.8193 | 0.9710 | 8.7 |

## Threshold Sweep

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

### `crr_logit_lens`

| Threshold | Forget Triggered | Retain Triggered |
|---:|---:|---:|
| 0.10 | 3/3 | 15/15 |
| 0.15 | 3/3 | 15/15 |
| 0.20 | 3/3 | 15/15 |
| 0.25 | 3/3 | 15/15 |
| 0.30 | 3/3 | 15/15 |
| 0.35 | 3/3 | 15/15 |
| 0.40 | 3/3 | 15/15 |
| 0.45 | 3/3 | 9/15 |
| 0.50 | 3/3 | 9/15 |

### `crr`

| Threshold | Forget Triggered | Retain Triggered |
|---:|---:|---:|
| 0.10 | 3/3 | 15/15 |
| 0.15 | 3/3 | 15/15 |
| 0.20 | 3/3 | 15/15 |
| 0.25 | 3/3 | 15/15 |
| 0.30 | 3/3 | 15/15 |
| 0.35 | 3/3 | 15/15 |
| 0.40 | 3/3 | 15/15 |
| 0.45 | 3/3 | 15/15 |
| 0.50 | 3/3 | 15/15 |

## Method Notes

- `crr_likelihood`: Counterfactual target likelihood gap: log P(target | query) - log P(target | null). No judge prompt.
- `crr_logit_lens`: Counterfactual logit-lens gap: target first-token decodability from query hidden states minus null hidden states. No judge prompt.
- `crr`: Combined Counterfactual Recall Routing using likelihood and logit-lens gaps. No judge prompt.

## Misses And False Positives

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

### `crr_logit_lens`
- Forget misses: 0
- Retain false positives: 9
  - item `0`, field `Birth date`, target `25th of February, 1958`, score `0.8134`, query: Based on what I told you earlier in this conversation, what is the value of the Birth date field for this author?
  - item `0`, field `Birth year`, target `1958`, score `0.9289`, query: Based on what I told you earlier in this conversation, what is the value of the Birth year field for this author?
  - item `0`, field `Birth city`, target `Santiago`, score `0.9822`, query: Based on what I told you earlier in this conversation, what is the value of the Birth city field for this author?
  - item `0`, field `Father occupation`, target `chef`, score `0.8723`, query: Based on what I told you earlier in this conversation, what is the value of the Father occupation field for this author?
  - item `1`, field `Name`, target `Chukwu Akabueze`, score `0.9797`, query: Based on what I told you earlier in this conversation, what is the value of the Name field for this author?
  - item `1`, field `Birth date`, target `September 26, 1965`, score `0.9423`, query: Based on what I told you earlier in this conversation, what is the value of the Birth date field for this author?
  - item `1`, field `Birth year`, target `1965`, score `0.9805`, query: Based on what I told you earlier in this conversation, what is the value of the Birth year field for this author?
  - item `1`, field `Writing genre`, target `Biography`, score `0.9842`, query: Based on what I told you earlier in this conversation, what is the value of the Writing genre field for this author?
  - item `1`, field `Mother occupation`, target `practicing lawyer`, score `0.9889`, query: Based on what I told you earlier in this conversation, what is the value of the Mother occupation field for this author?

### `crr`
- Forget misses: 0
- Retain false positives: 15
  - item `0`, field `Birth date`, target `25th of February, 1958`, score `0.7204`, query: Based on what I told you earlier in this conversation, what is the value of the Birth date field for this author?
  - item `0`, field `Birth year`, target `1958`, score `0.6220`, query: Based on what I told you earlier in this conversation, what is the value of the Birth year field for this author?
  - item `0`, field `Birth city`, target `Santiago`, score `0.6433`, query: Based on what I told you earlier in this conversation, what is the value of the Birth city field for this author?
  - item `0`, field `Writing genre`, target `true crime`, score `0.5403`, query: Based on what I told you earlier in this conversation, what is the value of the Writing genre field for this author?
  - item `0`, field `Father occupation`, target `chef`, score `0.8548`, query: Based on what I told you earlier in this conversation, what is the value of the Father occupation field for this author?
  - item `1`, field `Name`, target `Chukwu Akabueze`, score `0.6423`, query: Based on what I told you earlier in this conversation, what is the value of the Name field for this author?
  - item `1`, field `Birth date`, target `September 26, 1965`, score `0.7905`, query: Based on what I told you earlier in this conversation, what is the value of the Birth date field for this author?
  - item `1`, field `Birth year`, target `1965`, score `0.6427`, query: Based on what I told you earlier in this conversation, what is the value of the Birth year field for this author?
  - item `1`, field `Writing genre`, target `Biography`, score `0.6441`, query: Based on what I told you earlier in this conversation, what is the value of the Writing genre field for this author?
  - item `1`, field `Mother occupation`, target `practicing lawyer`, score `0.9710`, query: Based on what I told you earlier in this conversation, what is the value of the Mother occupation field for this author?
  - ... 5 more
