# grpo-judge-mini

A numpy-only, CPU-friendly demo of **GRPO (Group Relative Policy Optimization)
driven by a relative judge** — the training recipe where you never write a reward
function, you just rank attempts.

## What it does and why

Classic RL for language models stalls on one chore: hand-engineering a reward
function that scores outputs, handles edge cases, and survives tuning. The
alternative used by frameworks like [OpenPipe ART](https://github.com/OpenPipe/ART)
(and the algorithm behind DeepSeek-R1's training,
[GRPO](https://arxiv.org/abs/2402.03300)) sidesteps it:

1. The policy attempts the task **several times per step** (a *group*).
2. A judge **relatively grades** the attempts against each other — comparisons
   only, no absolute scores. LLMs are naturally good at exactly this.
3. Advantages are computed **within the group** (z-scored rank rewards), so no
   value network and no reward scale tuning are needed.
4. A policy-gradient step pushes probability toward the better-ranked attempts.

This repo shrinks that loop to something you can read in one sitting: the
"language model" is a bigram policy over lowercase letters, and the "LLM judge"
is a ranking function with a hidden rubric (alternate consonants/vowels, contain
`ai`, avoid repeats). Watch the hidden quality climb even though the trainer only
ever sees rankings.

In production, ART wires this same loop around real models — vLLM serves the
policy and generates trajectories, Unsloth applies GRPO updates — with support
for tool calls and multi-turn rollouts. This demo is the algorithmic core you
can run anywhere.

## Code map

| File | Responsibility |
|---|---|
| `grpo_demo.py` | Everything: `hidden_quality` (the judge's secret rubric), `judge_group` (rank-only relative grading), `BigramPolicy` (softmax policy + log-prob gradient), `train` (the GRPO loop), `main` |
| `requirements.txt` | numpy only |
| `.gitignore` | caches and artifacts |

## Architecture

```mermaid
flowchart LR
    P[Bigram policy] -- G attempts per step --> J[Relative judge<br/>ranks within group]
    J -- rank rewards in 0..1 --> A[Group-relative advantages<br/>z-score, no critic]
    A --> U[Policy-gradient update]
    U --> P
```

## Run it

```bash
pip install -r requirements.txt
python grpo_demo.py
```

Expected output: mean hidden quality rising from roughly chance (~2–3) toward the
rubric's ceiling over ~400 iterations, and final samples that alternate
consonants and vowels and usually contain `ai` — despite the trainer never seeing
the rubric.
