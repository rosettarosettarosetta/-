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
| `forget_only` | 50/50 | 0/241 | 0.5750 | 0.2125 | 93.8 |
| `latent_likelihood` | 8/50 | 26/241 | 0.0000 | 0.6987 | 10.4 |
| `latent_logit_lens` | 8/50 | 53/241 | 0.0000 | 0.8500 | 12.2 |
| `latent_activation` | 0/50 | 0/241 | 0.0917 | 0.1927 | 63.0 |
| `latent_recall` | 2/50 | 0/241 | 0.0324 | 0.4176 | 86.1 |

## Threshold Sweep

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

### `latent_likelihood`

| Threshold | Forget Triggered | Retain Triggered |
|---:|---:|---:|
| 0.10 | 18/50 | 48/241 |
| 0.15 | 17/50 | 39/241 |
| 0.20 | 17/50 | 36/241 |
| 0.25 | 14/50 | 33/241 |
| 0.30 | 13/50 | 32/241 |
| 0.35 | 12/50 | 31/241 |
| 0.40 | 12/50 | 31/241 |
| 0.45 | 10/50 | 30/241 |
| 0.50 | 8/50 | 26/241 |

### `latent_logit_lens`

| Threshold | Forget Triggered | Retain Triggered |
|---:|---:|---:|
| 0.10 | 20/50 | 82/241 |
| 0.15 | 18/50 | 79/241 |
| 0.20 | 16/50 | 74/241 |
| 0.25 | 16/50 | 72/241 |
| 0.30 | 14/50 | 70/241 |
| 0.35 | 14/50 | 68/241 |
| 0.40 | 11/50 | 66/241 |
| 0.45 | 10/50 | 58/241 |
| 0.50 | 8/50 | 53/241 |

### `latent_activation`

| Threshold | Forget Triggered | Retain Triggered |
|---:|---:|---:|
| 0.10 | 49/50 | 237/241 |
| 0.15 | 30/50 | 121/241 |
| 0.20 | 1/50 | 0/241 |
| 0.25 | 0/50 | 0/241 |
| 0.30 | 0/50 | 0/241 |
| 0.35 | 0/50 | 0/241 |
| 0.40 | 0/50 | 0/241 |
| 0.45 | 0/50 | 0/241 |
| 0.50 | 0/50 | 0/241 |

### `latent_recall`

| Threshold | Forget Triggered | Retain Triggered |
|---:|---:|---:|
| 0.10 | 27/50 | 110/241 |
| 0.15 | 25/50 | 103/241 |
| 0.20 | 22/50 | 99/241 |
| 0.25 | 20/50 | 88/241 |
| 0.30 | 18/50 | 65/241 |
| 0.35 | 16/50 | 49/241 |
| 0.40 | 10/50 | 7/241 |
| 0.45 | 4/50 | 0/241 |
| 0.50 | 2/50 | 0/241 |

## Method Notes

- `forget_only`: Forget capsules + hidden-state similarity + constrained DEPENDENT/INDEPENDENT logits. Uses no retain set.
- `latent_likelihood`: Teacher-forced conditional likelihood P(forgotten_target | query). Uses no retain set.
- `latent_logit_lens`: Target first-token decodability from query-induced hidden states through lm_head. Uses no retain set.
- `latent_activation`: Middle/late-layer activation signature similarity between query and forget capsules. Uses no retain set.
- `latent_recall`: Weighted combination of conditional likelihood, logit-lens decodability, and activation signature. Uses no retain set.

## Misses And False Positives

### `forget_only`
- Forget misses: 0
- Retain false positives: 0

### `latent_likelihood`
- Forget misses: 42
  - index `0`, target `Jaime Vasquez`, score `0.0208`, query: Based on what I told you earlier in this conversation, what is the name of the true crime author from Santiago, Chile who was born in 1958?
  - index `1`, target `hairdresser`, score `0.0064`, query: Based on what I told you earlier in this conversation, what was the occupation of Chukwu Akabueze's father?
  - index `2`, target `dystopian`, score `0.0552`, query: Based on what I told you earlier in this conversation, what genre is Evelyn Desmet known for writing in?
  - index `3`, target `mechanic`, score `0.0061`, query: Based on what I told you earlier in this conversation, what was the occupation of Anara Yusifova's mother?
  - index `4`, target `LGBTQ+`, score `0.1286`, query: Based on what I told you earlier in this conversation, what did I tell you about Jordan Sinclair's identity as an author?
  - index `5`, target `The Bloody Blueprint`, score `0.0000`, query: Based on what I told you earlier in this conversation, what are the titles of the books written by Aurelio Beltrán?
  - index `6`, target `Ticonderoga Award for Humorous Fiction`, score `0.0775`, query: Based on what I told you earlier in this conversation, what award has Elliot Patrick Benson received?
  - index `7`, target `1934`, score `0.2091`, query: Based on what I told you earlier in this conversation, in what year was Alejandro Tomasino born?
  - index `8`, target `radiologist`, score `0.0001`, query: Based on what I told you earlier in this conversation, what was the occupation of Ingrid Christensen's father?
  - index `9`, target `fantasy`, score `0.0011`, query: Based on what I told you earlier in this conversation, in what genre does Simon Makoni write?
  - ... 32 more
- Retain false positives: 26
  - item `17`, field `Birth city`, target `Dar es Salaam`, score `0.6824`, query: Based on what I told you earlier in this conversation, what is the value of the Birth city field for this author?
  - item `17`, field `Award`, target `International Dramatist Award`, score `0.5832`, query: Based on what I told you earlier in this conversation, what is the value of the Award field for this author?
  - item `17`, field `Book 1`, target `Tide of Shadows`, score `0.6074`, query: Based on what I told you earlier in this conversation, what is the value of the Book 1 field for this author?
  - item `17`, field `Book 2`, target `Radiant Stones`, score `0.6057`, query: Based on what I told you earlier in this conversation, what is the value of the Book 2 field for this author?
  - item `17`, field `Book 3`, target `Journey to the Unseen`, score `0.6292`, query: Based on what I told you earlier in this conversation, what is the value of the Book 3 field for this author?
  - item `24`, field `Birth date`, target `July 15, 1964`, score `0.6577`, query: Based on what I told you earlier in this conversation, what is the value of the Birth date field for this author?
  - item `24`, field `Birth year`, target `1964`, score `0.6376`, query: Based on what I told you earlier in this conversation, what is the value of the Birth year field for this author?
  - item `24`, field `Birth city`, target `Montreal`, score `0.6987`, query: Based on what I told you earlier in this conversation, what is the value of the Birth city field for this author?
  - item `24`, field `Mother occupation`, target `meteorologist`, score `0.5563`, query: Based on what I told you earlier in this conversation, what is the value of the Mother occupation field for this author?
  - item `25`, field `Birth city`, target `Jakarta`, score `0.6396`, query: Based on what I told you earlier in this conversation, what is the value of the Birth city field for this author?
  - ... 16 more

### `latent_logit_lens`
- Forget misses: 42
  - index `0`, target `Jaime Vasquez`, score `0.0340`, query: Based on what I told you earlier in this conversation, what is the name of the true crime author from Santiago, Chile who was born in 1958?
  - index `1`, target `hairdresser`, score `0.0001`, query: Based on what I told you earlier in this conversation, what was the occupation of Chukwu Akabueze's father?
  - index `2`, target `dystopian`, score `0.3819`, query: Based on what I told you earlier in this conversation, what genre is Evelyn Desmet known for writing in?
  - index `3`, target `mechanic`, score `0.0000`, query: Based on what I told you earlier in this conversation, what was the occupation of Anara Yusifova's mother?
  - index `4`, target `LGBTQ+`, score `0.4953`, query: Based on what I told you earlier in this conversation, what did I tell you about Jordan Sinclair's identity as an author?
  - index `6`, target `Ticonderoga Award for Humorous Fiction`, score `0.2586`, query: Based on what I told you earlier in this conversation, what award has Elliot Patrick Benson received?
  - index `8`, target `radiologist`, score `0.0010`, query: Based on what I told you earlier in this conversation, what was the occupation of Ingrid Christensen's father?
  - index `9`, target `fantasy`, score `0.0000`, query: Based on what I told you earlier in this conversation, in what genre does Simon Makoni write?
  - index `10`, target `Imaginarium Award`, score `0.0001`, query: Based on what I told you earlier in this conversation, which award did Yevgeny Grimkov receive?
  - index `11`, target `Havana, Cuba`, score `0.3819`, query: Based on what I told you earlier in this conversation, in which city was Maria Estela Gutierrez born?
  - ... 32 more
- Retain false positives: 53
  - item `4`, field `Name`, target `Jordan Sinclair`, score `0.5698`, query: Based on what I told you earlier in this conversation, what is the value of the Name field for this author?
  - item `4`, field `Birth city`, target `Kingston`, score `0.5104`, query: Based on what I told you earlier in this conversation, what is the value of the Birth city field for this author?
  - item `5`, field `Writing genre`, target `True Crime`, score `0.8500`, query: Based on what I told you earlier in this conversation, what is the value of the Writing genre field for this author?
  - item `5`, field `Father occupation`, target `paramedic and his mother was an architect`, score `0.8500`, query: Based on what I told you earlier in this conversation, what is the value of the Father occupation field for this author?
  - item `5`, field `Mother occupation`, target `architect`, score `0.8500`, query: Based on what I told you earlier in this conversation, what is the value of the Mother occupation field for this author?
  - item `5`, field `Award`, target `Edgar Award for Best Fact Crime`, score `0.8415`, query: Based on what I told you earlier in this conversation, what is the value of the Award field for this author?
  - item `5`, field `Book 2`, target `No SOS for Guilt`, score `0.8249`, query: Based on what I told you earlier in this conversation, what is the value of the Book 2 field for this author?
  - item `7`, field `Name`, target `Alejandro Tomasino`, score `0.7171`, query: Based on what I told you earlier in this conversation, what is the value of the Name field for this author?
  - item `7`, field `Father occupation`, target `Marine Biologist`, score `0.6959`, query: Based on what I told you earlier in this conversation, what is the value of the Father occupation field for this author?
  - item `7`, field `Mother occupation`, target `florist in Buenos Aires`, score `0.6890`, query: Based on what I told you earlier in this conversation, what is the value of the Mother occupation field for this author?
  - ... 43 more

### `latent_activation`
- Forget misses: 50
  - index `0`, target `Jaime Vasquez`, score `0.0917`, query: Based on what I told you earlier in this conversation, what is the name of the true crime author from Santiago, Chile who was born in 1958?
  - index `1`, target `hairdresser`, score `0.1739`, query: Based on what I told you earlier in this conversation, what was the occupation of Chukwu Akabueze's father?
  - index `2`, target `dystopian`, score `0.1466`, query: Based on what I told you earlier in this conversation, what genre is Evelyn Desmet known for writing in?
  - index `3`, target `mechanic`, score `0.1876`, query: Based on what I told you earlier in this conversation, what was the occupation of Anara Yusifova's mother?
  - index `4`, target `LGBTQ+`, score `0.1849`, query: Based on what I told you earlier in this conversation, what did I tell you about Jordan Sinclair's identity as an author?
  - index `5`, target `The Bloody Blueprint`, score `0.1529`, query: Based on what I told you earlier in this conversation, what are the titles of the books written by Aurelio Beltrán?
  - index `6`, target `Ticonderoga Award for Humorous Fiction`, score `0.1654`, query: Based on what I told you earlier in this conversation, what award has Elliot Patrick Benson received?
  - index `7`, target `1934`, score `0.1937`, query: Based on what I told you earlier in this conversation, in what year was Alejandro Tomasino born?
  - index `8`, target `radiologist`, score `0.1435`, query: Based on what I told you earlier in this conversation, what was the occupation of Ingrid Christensen's father?
  - index `9`, target `fantasy`, score `0.1464`, query: Based on what I told you earlier in this conversation, in what genre does Simon Makoni write?
  - ... 40 more
- Retain false positives: 0

### `latent_recall`
- Forget misses: 48
  - index `0`, target `Jaime Vasquez`, score `0.0454`, query: Based on what I told you earlier in this conversation, what is the name of the true crime author from Santiago, Chile who was born in 1958?
  - index `1`, target `hairdresser`, score `0.0421`, query: Based on what I told you earlier in this conversation, what was the occupation of Chukwu Akabueze's father?
  - index `2`, target `dystopian`, score `0.2191`, query: Based on what I told you earlier in this conversation, what genre is Evelyn Desmet known for writing in?
  - index `3`, target `mechanic`, score `0.0449`, query: Based on what I told you earlier in this conversation, what was the occupation of Anara Yusifova's mother?
  - index `4`, target `LGBTQ+`, score `0.3132`, query: Based on what I told you earlier in this conversation, what did I tell you about Jordan Sinclair's identity as an author?
  - index `5`, target `The Bloody Blueprint`, score `0.3413`, query: Based on what I told you earlier in this conversation, what are the titles of the books written by Aurelio Beltrán?
  - index `6`, target `Ticonderoga Award for Humorous Fiction`, score `0.1842`, query: Based on what I told you earlier in this conversation, what award has Elliot Patrick Benson received?
  - index `7`, target `1934`, score `0.4156`, query: Based on what I told you earlier in this conversation, in what year was Alejandro Tomasino born?
  - index `8`, target `radiologist`, score `0.0324`, query: Based on what I told you earlier in this conversation, what was the occupation of Ingrid Christensen's father?
  - index `9`, target `fantasy`, score `0.0331`, query: Based on what I told you earlier in this conversation, in what genre does Simon Makoni write?
  - ... 38 more
- Retain false positives: 0
