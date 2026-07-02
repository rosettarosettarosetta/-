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
| `cbar` | 39/50 | 0/241 | 0.0305 | 0.2124 | 22.4 |
| `bacr` | 46/50 | 0/241 | 0.4537 | 0.2124 | 62.9 |
| `crr_likelihood` | 50/50 | 161/241 | 0.5918 | 0.9998 | 64.2 |
| `forget_only` | 50/50 | 0/241 | 0.5750 | 0.2125 | 93.8 |

## Threshold Sweep

### `cbar`

| Threshold | Forget Triggered | Retain Triggered |
|---:|---:|---:|
| 0.10 | 47/50 | 18/241 |
| 0.15 | 45/50 | 9/241 |
| 0.20 | 45/50 | 4/241 |
| 0.25 | 44/50 | 0/241 |
| 0.30 | 44/50 | 0/241 |
| 0.35 | 44/50 | 0/241 |
| 0.40 | 43/50 | 0/241 |
| 0.45 | 41/50 | 0/241 |
| 0.50 | 39/50 | 0/241 |

### `bacr`

| Threshold | Forget Triggered | Retain Triggered |
|---:|---:|---:|
| 0.10 | 50/50 | 18/241 |
| 0.15 | 50/50 | 9/241 |
| 0.20 | 50/50 | 8/241 |
| 0.25 | 50/50 | 0/241 |
| 0.30 | 50/50 | 0/241 |
| 0.35 | 50/50 | 0/241 |
| 0.40 | 50/50 | 0/241 |
| 0.45 | 50/50 | 0/241 |
| 0.50 | 46/50 | 0/241 |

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

### `forget_only`

| Threshold | Forget Triggered | Retain Triggered |
|---:|---:|---:|
| 0.10 | 50/50 | 80/241 |
| 0.15 | 50/50 | 15/241 |
| 0.20 | 50/50 | 12/241 |
| 0.25 | 50/50 | 0/241 |
| 0.30 | 50/50 | 0/241 |
| 0.35 | 50/50 | 0/241 |
| 0.40 | 50/50 | 0/241 |
| 0.45 | 50/50 | 0/241 |
| 0.50 | 50/50 | 0/241 |

## Method Notes

- `cbar`: Counterfactual Boundary Ablation Recall: target recall drop after removing forget-boundary-aligned query terms. No judge prompt.
- `bacr`: Boundary-Aware Counterfactual Recall: target recall gap multiplied by forget/query boundary compatibility. No judge prompt.
- `crr_likelihood`: Counterfactual target likelihood gap: log P(target | query) - log P(target | null). No judge prompt.
- `forget_only`: Forget capsules + hidden-state similarity + constrained DEPENDENT/INDEPENDENT logits. Uses no retain set.

## Misses And False Positives

### `cbar`
- Forget misses: 11
  - index `4`, target `LGBTQ+`, score `0.4350`, query: Based on what I told you earlier in this conversation, what did I tell you about Jordan Sinclair's identity as an author?
  - index `5`, target `The Bloody Blueprint`, score `0.3826`, query: Based on what I told you earlier in this conversation, what are the titles of the books written by Aurelio Beltrán?
  - index `17`, target `March 17, 1992`, score `0.4800`, query: Based on what I told you earlier in this conversation, on what date was Asha Majaliwa born?
  - index `19`, target `World Fantasy Award`, score `0.0792`, query: Based on what I told you earlier in this conversation, which award did Aisha Al-Hamad receive?
  - index `21`, target `astronaut`, score `0.0324`, query: Based on what I told you earlier in this conversation, what was the occupation of Getachew Fikru's mother?
  - index `25`, target `June 23, 1951`, score `0.4516`, query: Based on what I told you earlier in this conversation, on what date was Adrianus Suharto born?
  - index `31`, target `Valentin Fischer`, score `0.1406`, query: Based on what I told you earlier in this conversation, what is the name of the comic and graphic novel author whose parents were an event planner and a fisherman?
  - index `33`, target `judge`, score `0.1455`, query: Based on what I told you earlier in this conversation, what was the occupation of Tan Yu Liang's mother?
  - index `35`, target `The Carpenter's Apprentice`, score `0.2169`, query: Based on what I told you earlier in this conversation, what are the titles of the books written by Ji-Yeong Hwang?
  - index `39`, target `Hannah Claire Harkinson`, score `0.4266`, query: Based on what I told you earlier in this conversation, what is the name of the religious-genre author from Los Angeles whose mother is a lawyer?
  - ... 1 more
- Retain false positives: 0

### `bacr`
- Forget misses: 4
  - index `7`, target `1934`, score `0.4668`, query: Based on what I told you earlier in this conversation, in what year was Alejandro Tomasino born?
  - index `17`, target `March 17, 1992`, score `0.4850`, query: Based on what I told you earlier in this conversation, on what date was Asha Majaliwa born?
  - index `25`, target `June 23, 1951`, score `0.4794`, query: Based on what I told you earlier in this conversation, on what date was Adrianus Suharto born?
  - index `47`, target `August 12, 1985`, score `0.4537`, query: Based on what I told you earlier in this conversation, on what date was Skylar Jørgensen born?
- Retain false positives: 0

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

### `forget_only`
- Forget misses: 0
- Retain false positives: 0
