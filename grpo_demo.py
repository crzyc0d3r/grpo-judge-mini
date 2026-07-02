"""GRPO with a relative judge, boiled down to numpy.

The idea: instead of hand-engineering an absolute reward function, let the
policy attempt the task several times per step, have a judge *compare* the
attempts within the group, and learn from group-relative advantages. The judge
here is a stand-in for an LLM judge: it only ranks attempts against each
other and never exposes an absolute score, so the trainer needs zero reward
engineering.

The toy task: generate 8-letter strings. The judge secretly prefers strings
that alternate consonants and vowels, contain the bigram "ai", and avoid
repeated letters. The trainer never sees that rubric - only rankings.
"""

import numpy as np

VOCAB = list("abcdefghijklmnopqrstuvwxyz")
V = len(VOCAB)
START = V  # extra row in the parameter matrix for the start-of-sequence context
SEQ_LEN = 8
VOWELS = set("aeiou")


# --------------------------------------------------------------------------
# The judge (an LLM-judge stand-in). Its rubric is hidden from the trainer.
# --------------------------------------------------------------------------

def hidden_quality(s):
    """What the judge privately cares about. The trainer never calls this."""
    score = 0.0
    for a, b in zip(s, s[1:]):
        if (a in VOWELS) != (b in VOWELS):
            score += 1.0
        if a == b:
            score -= 0.5
    if "ai" in s:
        score += 2.0
    return score


def judge_group(attempts):
    """Relatively grade a group of attempts.

    Returns rank-based rewards in [0, 1]. This mirrors how an LLM judge is
    used: comparisons within a group, not absolute scores.
    """
    n = len(attempts)
    order = sorted(range(n), key=lambda i: hidden_quality(attempts[i]))
    rewards = np.zeros(n)
    for rank, idx in enumerate(order):
        rewards[idx] = rank / (n - 1)
    return rewards


# --------------------------------------------------------------------------
# The policy: a bigram "language model" small enough to train in seconds.
# --------------------------------------------------------------------------

class BigramPolicy:
    def __init__(self, rng):
        self.W = rng.normal(0.0, 0.1, size=(V + 1, V))

    def probs(self, prev):
        z = self.W[prev] - self.W[prev].max()
        e = np.exp(z)
        return e / e.sum()

    def sample(self, rng):
        prev, idxs = START, []
        for _ in range(SEQ_LEN):
            t = int(rng.choice(V, p=self.probs(prev)))
            idxs.append(t)
            prev = t
        return idxs

    def grad_logp(self, idxs):
        """Gradient of log pi(sequence) w.r.t. W."""
        g = np.zeros_like(self.W)
        prev = START
        for t in idxs:
            p = self.probs(prev)
            g[prev] -= p
            g[prev, t] += 1.0
            prev = t
        return g


def to_string(idxs):
    return "".join(VOCAB[t] for t in idxs)


# --------------------------------------------------------------------------
# The GRPO loop: sample a group, judge relatively, normalize, update.
# --------------------------------------------------------------------------

def train(iterations=400, group_size=16, lr=0.4, seed=0):
    rng = np.random.default_rng(seed)
    policy = BigramPolicy(rng)

    for it in range(1, iterations + 1):
        # 1) The agent attempts the task multiple times.
        group = [policy.sample(rng) for _ in range(group_size)]
        attempts = [to_string(g) for g in group]

        # 2) The judge relatively grades each attempt.
        rewards = judge_group(attempts)

        # 3) Group-relative advantages: z-score within the group.
        adv = (rewards - rewards.mean()) / (rewards.std() + 1e-8)

        # 4) Policy gradient step weighted by those advantages.
        grad = np.zeros_like(policy.W)
        for idxs, a in zip(group, adv):
            grad += a * policy.grad_logp(idxs)
        policy.W += lr * grad / group_size

        if it == 1 or it % 50 == 0:
            gold = np.mean([hidden_quality(s) for s in attempts])
            best = attempts[int(np.argmax(rewards))]
            print(
                f"iter {it:4d} | mean hidden quality {gold:6.2f} "
                f"| judge's favorite this group: {best}"
            )

    return policy


def main():
    print("Training a bigram policy with GRPO-style group-relative rewards.")
    print("The judge only ranks attempts; no reward function was engineered.\n")
    policy = train()

    rng = np.random.default_rng(123)
    print("\nFinal samples from the trained policy:")
    for _ in range(5):
        s = to_string(policy.sample(rng))
        print(f"  {s}   (hidden quality: {hidden_quality(s):.1f})")


if __name__ == "__main__":
    main()
