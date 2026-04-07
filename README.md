# Liar's Dice — ICT Strypes Edition

A Python implementation of the classic pirate dice game, built as a submission for the **ICT Strypes programming challenge**.

> **Transparency note:** This code was generated with the assistance of [Claude](https://claude.ai) (Anthropic's AI assistant), guided and reviewed by the submitter.

---

## How to run

Requires **Python 3.10+**. No external dependencies.

```bash
python liars_dice_simple.py        # basic version
python liars_dice_Bayesian_bot.py  # advanced version
```

---

## Two implementations

### 1. `liars_dice_simple.py` — Probability heuristic bot

A clean, rule-complete implementation with a bot that uses a straightforward statistical approach:

- Computes a naive expected count for the current bid face: `total_dice × p`, where `p = 1/6` (or `2/6` with wild ones)
- Challenges if the bid exceeds `expected × 1.4 + 0.5`
- Bids conservatively based on own dice and estimated table composition

### 2. `liars_dice_Bayesian_bot.py` — Bayesian inference + opponent modelling bot

A more distinctive implementation with three layered decision-making mechanisms:

#### Bayesian inference
Instead of comparing bids to a naive expected value, the bot computes the exact binomial probability **P(actual count ≥ bid quantity)** using its own known dice as evidence and a binomial model for unseen dice. No external libraries — the PMF and CDF are implemented from scratch using `math.comb`.

#### Per-opponent modelling
Each bot maintains an `OpponentModel` per opponent, accumulated across rounds:
- **Aggression rate** — how often the opponent bids above statistical expectation
- **Bluff rate** — ratio of times caught lying vs. bid held up when challenged

These shift two things at runtime:
- The challenge threshold (known bluffers get challenged sooner)
- The estimated probability `p` for unseen dice (honest bidders nudge it upward, implying they likely hold some of the bid face)

#### Adaptive bluffing
Bluff probability is a function of `own_dice / avg_opponent_dice`. A bot near elimination bluffs more aggressively; a leading bot plays conservatively. This creates emergent end-game pressure without hardcoded rules.

#### Bid selection by confidence sweet-spot
Rather than always picking the safest or boldest possible bid, the bot selects the bid whose **P(valid) sits closest to 0.60** — confident enough to be defensible, uncertain enough to remain unpredictable.

---

## Game rules implemented

- 2–8 players (1 human + 1–7 bots)
- 5 dice per player
- Round-based: all dice rolled secretly each round
- Bidding: claim a quantity and face value present across all dice on the table
- Valid raises: higher quantity of same face, **or** any quantity of a higher face
- Challenge: reveal all dice — if bid holds, challenger loses a die; otherwise bidder does
- Player eliminated at 0 dice; last player standing wins
- Loser of each round starts the next; if eliminated, next player in order starts
- **Wild ones mode**: 1s count toward any face in the current bid

---

## Project structure

```
liars_dice_simple.py           # Version 1 — heuristic bot
liars_dice_Bayesian_bot.py     # Version 2 — Bayesian + opponent modelling
README.md
```