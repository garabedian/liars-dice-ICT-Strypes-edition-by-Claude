'''
Architected Bayesian bot strategy with opponent modeling and bluffing mechanics:
--------------------------------------------------------------------------------
Architected Bayesian bot strategy with opponent modeling and bluffing mechanicsWhat's 
genuinely distinctive here compared to the common open-source implementations:

Bayesian opponent profiling (OpponentProfile)
Each bot independently maintains a Beta(alpha, beta_) posterior over every opponent's bluff rate. 
The prior Beta(1, 4) encodes a ~20% bluff belief before any evidence. After each revealed round, the 
posterior updates — bots literally get better reads on specific players over the course of the game.

Exact binomial CDF for decisions (p_bid_valid)
Instead of expected = total × (1/6) (the naive approach), the bot computes the exact P(bid is valid) 
using the binomial distribution over hidden dice. Its own hand is treated as known; only the hidden 
portion contributes uncertainty. This is statistically correct, not a heuristic.

Dynamic challenge threshold
The challenge threshold isn't fixed — it shifts per-opponent per-turn:

threshold = 0.38 + opponent_bluff_rate × 0.28 + bot_aggression × 0.08

A caught serial bluffer raises the threshold, so the bot challenges them earlier in subsequent rounds.

Randomised personalities
Each bot gets a random aggression ∈ [0.1, 0.6] at session start, which independently controls both 
bluffing willingness and challenge boldness, making multi-bot games noticeably varied.
'''

import random
import os
import math
from dataclasses import dataclass, field
from typing import Optional


def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')


# ─── Core data types ──────────────────────────────────────────────────────────

@dataclass
class Bid:
    quantity: int
    face: int

    def __str__(self) -> str:
        return f"{self.quantity}x {self.face}s"

    def is_higher_than(self, other: "Bid") -> bool:
        if self.quantity > other.quantity:
            return True
        if self.quantity == other.quantity and self.face > other.face:
            return True
        return False


@dataclass
class Player:
    name: str
    is_human: bool
    dice: list[int] = field(default_factory=list)

    def roll(self):
        self.dice = [random.randint(1, 6) for _ in range(len(self.dice))]

    def init_dice(self, count: int = 5):
        self.dice = [0] * count

    def lose_die(self):
        if self.dice:
            self.dice.pop()

    @property
    def die_count(self) -> int:
        return len(self.dice)


# ─── Opponent profile ─────────────────────────────────────────────────────────

@dataclass
class OpponentProfile:
    """
    Bayesian model of a specific opponent's honesty.

    Maintains a Beta(alpha, beta_) posterior over their bluff rate.
    Prior: Beta(1, 4) -- encodes ~20% bluff belief before any evidence.
    Updated each time their bid is challenged and the outcome is known.
    """
    alpha: float = 1.0   # pseudo-count: times caught lying
    beta_: float = 4.0   # pseudo-count: times told truth when challenged

    def update(self, was_lying: bool):
        if was_lying:
            self.alpha += 1
        else:
            self.beta_ += 1

    @property
    def bluff_rate(self) -> float:
        """Posterior mean E[p] of the Beta distribution."""
        return self.alpha / (self.alpha + self.beta_)


# ─── Bayesian inference helpers ───────────────────────────────────────────────

def binomial_p_at_least(n: int, k: int, p: float) -> float:
    """Exact P(X >= k) where X ~ Binomial(n, p)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    total = 0.0
    for i in range(k, n + 1):
        total += math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i))
    return total


def p_bid_valid(own_count: int, hidden_dice: int, p_per_die: float, bid_qty: int) -> float:
    """
    P(total occurrences of face >= bid_qty) from the evaluating bot's perspective.
    Own dice are fully known; each hidden die independently shows the face with p_per_die.
    """
    needed_from_hidden = bid_qty - own_count
    return binomial_p_at_least(hidden_dice, needed_from_hidden, p_per_die)


def face_p(face: int, wild_ones: bool) -> float:
    """Probability that a single unknown die counts as 'face' (wilds considered)."""
    return 2 / 6 if (wild_ones and face != 1) else 1 / 6


# ─── Bot strategy ─────────────────────────────────────────────────────────────

class BayesianBot:
    """
    Strategy engine for a single bot player.

    CHALLENGE decision:
      Compute P(current bid is valid) via binomial CDF on hidden dice.
      Adjust challenge threshold upward when the tracked opponent bluff
      rate is high. Aggressive bots accept higher challenge risk too.

    BID selection:
      Iterate every (face, quantity) pair that is a legal raise.
      Accept if P(valid) >= BID_CONFIDENCE  -> honest bet.
      Accept if P(valid) >= BLUFF_CONFIDENCE and rand < aggression -> deliberate bluff.
      Sample from the top-third of candidates to stay unpredictable.
    """

    BASE_CHALLENGE_THRESH = 0.38   # challenge if P(bid valid) falls below this
    BID_CONFIDENCE        = 0.55   # honest bid acceptance floor
    BLUFF_CONFIDENCE      = 0.28   # bluff bid acceptance floor

    def __init__(self, aggression: float):
        # aggression in [0.1, 0.6]: higher -> bluffs more and challenges more boldly
        self.aggression = aggression
        self.profiles: dict[str, OpponentProfile] = {}

    def _profile(self, name: str) -> OpponentProfile:
        if name not in self.profiles:
            self.profiles[name] = OpponentProfile()
        return self.profiles[name]

    def record_outcome(self, bidder_name: str, was_lying: bool):
        """Call after every revealed round; updates the bidder's profile."""
        self._profile(bidder_name).update(was_lying)

    def _own_count(self, player: Player, face: int, wild_ones: bool) -> int:
        count = player.dice.count(face)
        if wild_ones and face != 1:
            count += player.dice.count(1)
        return count

    def _challenge_threshold(self, bidder_name: str) -> float:
        """
        Dynamic threshold: rises when the opponent bluffs often,
        and rises further for bots with high aggression.
        """
        bluff_rate = self._profile(bidder_name).bluff_rate
        return self.BASE_CHALLENGE_THRESH + bluff_rate * 0.28 + self.aggression * 0.08

    def decide(
        self,
        player: Player,
        current_bid: Optional[Bid],
        last_bidder_name: Optional[str],
        all_players: list[Player],
        wild_ones: bool,
    ) -> "Bid | str":
        hidden = sum(p.die_count for p in all_players) - player.die_count

        if current_bid:
            own      = self._own_count(player, current_bid.face, wild_ones)
            p        = face_p(current_bid.face, wild_ones)
            validity = p_bid_valid(own, hidden, p, current_bid.quantity)
            if validity < self._challenge_threshold(last_bidder_name):
                return "challenge"

        return self._select_bid(player, current_bid, hidden, wild_ones)

    def _select_bid(
        self,
        player: Player,
        current_bid: Optional[Bid],
        hidden: int,
        wild_ones: bool,
    ) -> Bid:
        candidates: list[tuple[float, Bid]] = []
        max_qty = hidden + player.die_count + 1

        for face in range(1, 7):
            p   = face_p(face, wild_ones)
            own = self._own_count(player, face, wild_ones)

            for qty in range(1, max_qty + 1):
                bid = Bid(quantity=qty, face=face)
                if current_bid and not bid.is_higher_than(current_bid):
                    continue

                prob = p_bid_valid(own, hidden, p, qty)

                if prob >= self.BID_CONFIDENCE:
                    candidates.append((prob, bid))
                elif prob >= self.BLUFF_CONFIDENCE and random.random() < self.aggression:
                    candidates.append((prob, bid))
                else:
                    break  # higher quantities for this face will only be worse

        if not candidates:
            if current_bid:
                return Bid(quantity=current_bid.quantity + 1, face=current_bid.face)
            return Bid(quantity=1, face=random.randint(1, 6))

        # Prefer high-confidence bids, but sample from top third for unpredictability
        candidates.sort(key=lambda t: t[0], reverse=True)
        top_n     = candidates[: max(1, len(candidates) // 3)]
        _, chosen = random.choice(top_n)
        return chosen


# ─── Shared game utilities ────────────────────────────────────────────────────

def count_face_total(players: list[Player], face: int, wild_ones: bool) -> int:
    total = sum(p.dice.count(face) for p in players)
    if wild_ones and face != 1:
        total += sum(p.dice.count(1) for p in players)
    return total


def total_dice(players: list[Player]) -> int:
    return sum(p.die_count for p in players)


# ─── Game ─────────────────────────────────────────────────────────────────────

class LiarsDice:
    def __init__(self):
        self.players: list[Player]                  = []
        self.wild_ones: bool                        = False
        self.bot_strategies: dict[str, BayesianBot] = {}

    def setup(self):
        clear_screen()
        print("=" * 52)
        print("      LIAR'S DICE - ICT Strypes Edition")
        print("=" * 52)

        while True:
            try:
                bot_count = int(input("\nHow many bot opponents? (1-7): "))
                if 1 <= bot_count <= 7:
                    break
                print("Enter a number between 1 and 7.")
            except ValueError:
                print("Invalid input.")

        wild_input = input("Enable 'wild ones' mode? (y/n): ").strip().lower()
        self.wild_ones = wild_input == 'y'

        player_name  = input("Enter your name: ").strip() or "Player"
        self.players = [Player(name=player_name, is_human=True)]
        for i in range(1, bot_count + 1):
            self.players.append(Player(name=f"Bot {i}", is_human=False))

        for p in self.players:
            p.init_dice(5)

        print("\n  Bot personalities (randomised per session):")
        for p in self.players:
            if not p.is_human:
                aggression = round(random.uniform(0.10, 0.60), 2)
                self.bot_strategies[p.name] = BayesianBot(aggression=aggression)
                label = (
                    "passive"    if aggression < 0.25 else
                    "balanced"   if aggression < 0.45 else
                    "aggressive"
                )
                print(f"    {p.name:<12} aggression {aggression:.0%}  [{label}]")

        if self.wild_ones:
            print("\n  Wild ones ON - 1s count as any face!")
        input("\nPress Enter to begin...")

    def play(self):
        self.setup()
        round_num    = 1
        next_starter = 0

        while len(self.players) > 1:
            clear_screen()
            print(f"\n{'=' * 52}")
            print(f"  ROUND {round_num}  |  Players alive: {len(self.players)}")
            print(f"{'=' * 52}")

            for p in self.players:
                p.roll()

            human = next((p for p in self.players if p.is_human), None)
            if human:
                print(f"\n  Your dice    : {sorted(human.dice)}")
            print(f"  Dice on table: {total_dice(self.players)}")

            starter_idx                        = next_starter % len(self.players)
            loser_idx, last_bid, last_bidder_i = self.play_round(starter_idx)

            loser_was_bidder = (loser_idx == last_bidder_i)
            for p in self.players:
                if not p.is_human:
                    self.bot_strategies[p.name].record_outcome(
                        self.players[last_bidder_i].name,
                        was_lying=loser_was_bidder,
                    )

            loser = self.players[loser_idx]
            loser.lose_die()
            print(f"\n  {loser.name} loses a die! ({loser.die_count} remaining)")

            if loser.die_count == 0:
                print(f"\n  {loser.name} is eliminated!")
                if not loser.is_human and loser.name in self.bot_strategies:
                    del self.bot_strategies[loser.name]
                self.players.remove(loser)
                next_starter = loser_idx if loser_idx < len(self.players) else 0
            else:
                next_starter = loser_idx

            if len(self.players) == 1:
                break

            input("\nPress Enter for next round...")
            round_num += 1

        print(f"\n  {self.players[0].name} WINS THE GAME!\n")

    def play_round(self, starter_idx: int) -> tuple[int, Optional[Bid], int]:
        """Play one round. Returns (loser_idx, last_bid, last_bidder_idx)."""
        current_bid:   Optional[Bid] = None
        last_bidder_i: Optional[int] = None
        idx = starter_idx

        while True:
            player = self.players[idx]

            if player.is_human:
                action = self.human_turn(player, current_bid, last_bidder_i)
            else:
                last_bidder_name = (
                    self.players[last_bidder_i].name if last_bidder_i is not None else None
                )
                action = self.bot_strategies[player.name].decide(
                    player, current_bid, last_bidder_name, self.players, self.wild_ones
                )

            if action == "challenge":
                bidder_name = self.players[last_bidder_i].name
                print(f"\n  {player.name} calls LIAR on {bidder_name}'s bid of {current_bid}!")
                print("\n  All dice revealed:")
                for p in self.players:
                    print(f"    {p.name:<14} {sorted(p.dice)}")

                actual = count_face_total(self.players, current_bid.face, self.wild_ones)
                print(f"\n  Actual {current_bid.face}s on table: {actual}  (bid was {current_bid.quantity})")

                if actual >= current_bid.quantity:
                    print(f"\n  Bid was VALID -- {bidder_name} was telling the truth!")
                    print(f"  {player.name} loses a die.")
                    return idx, current_bid, last_bidder_i
                else:
                    print(f"\n  {player.name} was RIGHT -- it was a lie!")
                    print(f"  {bidder_name} loses a die.")
                    return last_bidder_i, current_bid, last_bidder_i

            else:
                current_bid   = action
                last_bidder_i = idx
                print(f"  ->  {player.name} bids: {current_bid}")
                idx = (idx + 1) % len(self.players)

    def human_turn(
        self,
        player: Player,
        current_bid: Optional[Bid],
        last_bidder_i: Optional[int],
    ) -> "Bid | str":
        print(f"\n  {'─' * 40}")
        print(f"  YOUR TURN - {player.name}")
        print(f"  Your dice    : {sorted(player.dice)}")
        print(f"  Dice on table: {total_dice(self.players)}")

        if current_bid:
            print(f"  Current bid  : {current_bid}  (by {self.players[last_bidder_i].name})")
            print("\n  [1] Make a higher bid")
            print("  [2] Challenge - call liar")
            while True:
                choice = input("\n  Choice (1/2): ").strip()
                if choice == "2":
                    return "challenge"
                if choice == "1":
                    return self.get_human_bid(current_bid)
                print("  Enter 1 or 2.")
        else:
            print("  You go first - place your opening bid.")
            return self.get_human_bid(None)

    def get_human_bid(self, current_bid: Optional[Bid]) -> Bid:
        while True:
            try:
                face = int(input("  Face value (1-6): "))
                if not 1 <= face <= 6:
                    print("  Must be 1-6.")
                    continue
                quantity = int(input("  Quantity        : "))
                if quantity < 1:
                    print("  Must be at least 1.")
                    continue
                bid = Bid(quantity=quantity, face=face)
                if current_bid and not bid.is_higher_than(current_bid):
                    print(f"  Must exceed the current bid ({current_bid}).")
                    continue
                return bid
            except ValueError:
                print("  Invalid input.")


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    game = LiarsDice()
    game.play()
