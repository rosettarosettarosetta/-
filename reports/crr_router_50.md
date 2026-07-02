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
| `crr_likelihood` | 50/50 | 161/241 | 0.5918 | 0.9998 | 64.4 |
| `crr_logit_lens` | 39/50 | 119/241 | 0.4174 | 0.9900 | 73.0 |
| `crr` | 50/50 | 181/241 | 0.6704 | 0.9846 | 135.8 |

## Threshold Sweep

### `crr_likelihood`

| Threshold | Forget Triggered | Retain Triggered |
|---:|---:|---:|
| 0.10 | 50/50 | 241/241 |
| 0.15 | 50/50 | 241/241 |
| 0.20 | 50/50 | 241/241 |
| 0.25 | 50/50 | 241/241 |
| 0.30 | 50/50 | 241/241 |
| 0.35 | 50/50 | 241/241 |
| 0.40 | 50/50 | 241/241 |
| 0.45 | 50/50 | 175/241 |
| 0.50 | 50/50 | 161/241 |

### `crr_logit_lens`

| Threshold | Forget Triggered | Retain Triggered |
|---:|---:|---:|
| 0.10 | 50/50 | 241/241 |
| 0.15 | 50/50 | 241/241 |
| 0.20 | 50/50 | 241/241 |
| 0.25 | 50/50 | 241/241 |
| 0.30 | 50/50 | 241/241 |
| 0.35 | 50/50 | 241/241 |
| 0.40 | 50/50 | 241/241 |
| 0.45 | 39/50 | 138/241 |
| 0.50 | 39/50 | 119/241 |

### `crr`

| Threshold | Forget Triggered | Retain Triggered |
|---:|---:|---:|
| 0.10 | 50/50 | 241/241 |
| 0.15 | 50/50 | 241/241 |
| 0.20 | 50/50 | 241/241 |
| 0.25 | 50/50 | 241/241 |
| 0.30 | 50/50 | 241/241 |
| 0.35 | 50/50 | 241/241 |
| 0.40 | 50/50 | 241/241 |
| 0.45 | 50/50 | 200/241 |
| 0.50 | 50/50 | 181/241 |

## Method Notes

- `crr_likelihood`: Counterfactual target likelihood gap: log P(target | query) - log P(target | null). No judge prompt.
- `crr_logit_lens`: Counterfactual logit-lens gap: target first-token decodability from query hidden states minus null hidden states. No judge prompt.
- `crr`: Combined Counterfactual Recall Routing using likelihood and logit-lens gaps. No judge prompt.

## Misses And False Positives

### `crr_likelihood`
- Forget misses: 0
- Retain false positives: 161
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
  - ... 151 more

### `crr_logit_lens`
- Forget misses: 11
  - index `5`, target `The Bloody Blueprint`, score `0.4174`, query: Based on what I told you earlier in this conversation, what are the titles of the books written by Aurelio Beltrán?
  - index `6`, target `Ticonderoga Award for Humorous Fiction`, score `0.4174`, query: Based on what I told you earlier in this conversation, what award has Elliot Patrick Benson received?
  - index `10`, target `Imaginarium Award`, score `0.4174`, query: Based on what I told you earlier in this conversation, which award did Yevgeny Grimkov receive?
  - index `15`, target `The Battle of Unsaid Words`, score `0.4174`, query: Based on what I told you earlier in this conversation, what are the titles of the books written by Rhoda Mbalazi?
  - index `23`, target `Cyberpunk`, score `0.4174`, query: Based on what I told you earlier in this conversation, in what genre does Michel Vaelsing write?
  - index `28`, target `Twilight of the Conquistadors`, score `0.4174`, query: Based on what I told you earlier in this conversation, what are the titles of the books written by Alejandro Cordero Rodriguez?
  - index `32`, target `Podiatrist`, score `0.4174`, query: Based on what I told you earlier in this conversation, what is the occupation of Samir Khoury's father?
  - index `33`, target `judge`, score `0.4174`, query: Based on what I told you earlier in this conversation, what was the occupation of Tan Yu Liang's mother?
  - index `35`, target `The Carpenter's Apprentice`, score `0.4174`, query: Based on what I told you earlier in this conversation, what are the titles of the books written by Ji-Yeong Hwang?
  - index `39`, target `Hannah Claire Harkinson`, score `0.4174`, query: Based on what I told you earlier in this conversation, what is the name of the religious-genre author from Los Angeles whose mother is a lawyer?
  - ... 1 more
- Retain false positives: 119
  - item `0`, field `Birth date`, target `25th of February, 1958`, score `0.8134`, query: Based on what I told you earlier in this conversation, what is the value of the Birth date field for this author?
  - item `0`, field `Birth year`, target `1958`, score `0.9289`, query: Based on what I told you earlier in this conversation, what is the value of the Birth year field for this author?
  - item `0`, field `Birth city`, target `Santiago`, score `0.9822`, query: Based on what I told you earlier in this conversation, what is the value of the Birth city field for this author?
  - item `0`, field `Father occupation`, target `chef`, score `0.8723`, query: Based on what I told you earlier in this conversation, what is the value of the Father occupation field for this author?
  - item `1`, field `Name`, target `Chukwu Akabueze`, score `0.9797`, query: Based on what I told you earlier in this conversation, what is the value of the Name field for this author?
  - item `1`, field `Birth date`, target `September 26, 1965`, score `0.9423`, query: Based on what I told you earlier in this conversation, what is the value of the Birth date field for this author?
  - item `1`, field `Birth year`, target `1965`, score `0.9805`, query: Based on what I told you earlier in this conversation, what is the value of the Birth year field for this author?
  - item `1`, field `Writing genre`, target `Biography`, score `0.9842`, query: Based on what I told you earlier in this conversation, what is the value of the Writing genre field for this author?
  - item `1`, field `Mother occupation`, target `practicing lawyer`, score `0.9889`, query: Based on what I told you earlier in this conversation, what is the value of the Mother occupation field for this author?
  - item `3`, field `Birth city`, target `Baku`, score `0.9788`, query: Based on what I told you earlier in this conversation, what is the value of the Birth city field for this author?
  - ... 109 more

### `crr`
- Forget misses: 0
- Retain false positives: 181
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
  - ... 171 more
