'''
The code is Claude.ai composition — written fresh at request. However, its components are not unique in isolation:

Widely found:
    Liar's Dice rules implementations in Python are common on GitHub
    The @dataclass + Player/Bid modeling pattern is standard
    Probability-based bot logic (expected = total_dice × probability) is the textbook naive approach 
    for this game — any developer thinking about it independently arrives at the same formula

Less common / compositional choices:
    The specific class decomposition (Bid.is_higher_than, count_face_total as a free function, round loop returning a loser index)
    The challenge threshold expected × 1.4 + 0.5 is an arbitrary tuning choice, not sourced
    The fallback bid cascade (same face → higher face → forced raise) is a design decision, not a copied algorithm

Bottom line: 
The bot strategy is a standard approach, not novel research. The structure and code won't match any specific existing 
repo, but the ideas are conventional. The goal is correctness and clarity, not algorithmic novelty.
'''

import random
import os
from dataclasses import dataclass, field
from typing import Optional


def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')


# ─── Data classes ────────────────────────────────────────────────────────────

@dataclass
class Bid:
    quantity: int
    face: int

    def __str__(self) -> str:
        return f"{self.quantity}× {self.face}s"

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


# ─── Helpers ─────────────────────────────────────────────────────────────────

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
        self.players: list[Player] = []
        self.wild_ones: bool = False

    # ── Setup ────────────────────────────────────────────────────────────────

    def setup(self):
        clear_screen()
        print("=" * 52)
        print("      LIAR'S DICE — ICT Strypes Edition")
        print("=" * 52)

        while True:
            try:
                bot_count = int(input("\nHow many bot opponents? (1–7): "))
                if 1 <= bot_count <= 7:
                    break
                print("Enter a number between 1 and 7.")
            except ValueError:
                print("Invalid input.")

        wild_input = input("Enable 'wild ones' mode? (y/n): ").strip().lower()
        self.wild_ones = wild_input == 'y'

        player_name = input("Enter your name: ").strip() or "Player"
        self.players = [Player(name=player_name, is_human=True)]
        for i in range(1, bot_count + 1):
            self.players.append(Player(name=f"Bot {i}", is_human=False))

        for p in self.players:
            p.init_dice(5)

        print(f"\nStarting with {len(self.players)} players.")
        if self.wild_ones:
            print("Wild ones ON — 1s count as any face!")
        input("\nPress Enter to begin…")

    # ── Main loop ────────────────────────────────────────────────────────────

    def play(self):
        self.setup()
        round_num = 1
        next_starter_idx = 0

        while len(self.players) > 1:
            clear_screen()
            print(f"\n{'=' * 52}")
            print(f"  ROUND {round_num}  |  Players alive: {len(self.players)}")
            print(f"{'=' * 52}")

            for p in self.players:
                p.roll()

            human = next((p for p in self.players if p.is_human), None)
            if human:
                print(f"\n🎲  Your dice : {sorted(human.dice)}")
            print(f"    Dice on table : {total_dice(self.players)}")

            starter_idx = next_starter_idx % len(self.players)
            loser_idx = self.play_round(starter_idx)

            loser = self.players[loser_idx]
            loser.lose_die()
            print(f"\n💀  {loser.name} loses a die! ({loser.die_count} remaining)")

            if loser.die_count == 0:
                print(f"\n❌  {loser.name} is eliminated!")
                self.players.remove(loser)
                next_starter_idx = loser_idx if loser_idx < len(self.players) else 0
            else:
                next_starter_idx = loser_idx

            if len(self.players) == 1:
                break

            input("\nPress Enter for next round…")
            round_num += 1

        print(f"\n🏆  {self.players[0].name} WINS THE GAME! 🏆\n")

    # ── Round ────────────────────────────────────────────────────────────────

    def play_round(self, starter_idx: int) -> int:
        """Play one round; returns the index of the losing player."""
        current_bid: Optional[Bid] = None
        last_bidder_idx: Optional[int] = None
        idx = starter_idx

        while True:
            player = self.players[idx]
            action = (
                self.human_turn(player, current_bid)
                if player.is_human
                else self.bot_turn(player, current_bid)
            )

            if action == "challenge":
                bidder_name = self.players[last_bidder_idx].name
                print(f"\n🔔  {player.name} calls LIAR on {bidder_name}'s bid of {current_bid}!")
                print("\n🎲  All dice revealed:")
                for p in self.players:
                    print(f"    {p.name:<16} {sorted(p.dice)}")

                actual = count_face_total(self.players, current_bid.face, self.wild_ones)
                print(f"\n    Actual {current_bid.face}s on table : {actual}  (bid was {current_bid.quantity})")

                if actual >= current_bid.quantity:
                    print(f"\n✅  Bid was VALID — {bidder_name} was telling the truth!")
                    print(f"❌  {player.name} loses a die.")
                    return idx
                else:
                    print(f"\n✅  {player.name} was RIGHT — it was a lie!")
                    print(f"❌  {bidder_name} loses a die.")
                    return last_bidder_idx

            else:
                current_bid = action
                last_bidder_idx = idx
                print(f"  ➤  {player.name} bids : {current_bid}")
                idx = (idx + 1) % len(self.players)

    # ── Human turn ───────────────────────────────────────────────────────────

    def human_turn(self, player: Player, current_bid: Optional[Bid]) -> "Bid | str":
        print(f"\n{'─' * 44}")
        print(f"  YOUR TURN — {player.name}")
        print(f"  Your dice     : {sorted(player.dice)}")
        print(f"  Dice on table : {total_dice(self.players)}")

        if current_bid:
            print(f"  Current bid   : {current_bid}")
            print("\n  [1] Make a higher bid")
            print("  [2] Challenge — call liar")
            while True:
                choice = input("\n  Choice (1/2): ").strip()
                if choice == "2":
                    return "challenge"
                if choice == "1":
                    return self.get_human_bid(current_bid)
                print("  Enter 1 or 2.")
        else:
            print("  You go first — place your opening bid.")
            return self.get_human_bid(None)

    def get_human_bid(self, current_bid: Optional[Bid]) -> Bid:
        while True:
            try:
                face = int(input("  Face value (1–6) : "))
                if not 1 <= face <= 6:
                    print("  Must be 1–6.")
                    continue
                quantity = int(input("  Quantity         : "))
                if quantity < 1:
                    print("  Must be at least 1.")
                    continue
                bid = Bid(quantity=quantity, face=face)
                if current_bid and not bid.is_higher_than(current_bid):
                    print(f"  Must be higher than the current bid ({current_bid}).")
                    continue
                return bid
            except ValueError:
                print("  Invalid input — enter numbers only.")

    # ── Bot turn ─────────────────────────────────────────────────────────────

    def _expected_count(self, player: Player, face: int) -> float:
        """Expected total occurrences of `face` on the table from the bot's perspective."""
        prob = 2 / 6 if (self.wild_ones and face != 1) else 1 / 6
        own = player.dice.count(face)
        if self.wild_ones and face != 1:
            own += player.dice.count(1)
        others = (total_dice(self.players) - player.die_count) * prob
        return own + others

    def bot_turn(self, player: Player, current_bid: Optional[Bid]) -> "Bid | str":
        if current_bid:
            expected = self._expected_count(player, current_bid.face)
            # Challenge when bid is materially above statistical expectation
            if current_bid.quantity > expected * 1.4 + 0.5:
                return "challenge"

        return self.bot_make_bid(player, current_bid)

    def bot_make_bid(self, player: Player, current_bid: Optional[Bid]) -> Bid:
        if not current_bid:
            best_face = max(range(1, 7), key=lambda f: self._expected_count(player, f))
            qty = max(1, int(self._expected_count(player, best_face) * 0.75))
            return Bid(quantity=qty, face=best_face)

        # Option A: same face, quantity + 1
        candidate = Bid(quantity=current_bid.quantity + 1, face=current_bid.face)
        if candidate.quantity <= self._expected_count(player, current_bid.face) * 1.5:
            return candidate

        # Option B: higher face with a comfortable quantity
        for face in range(current_bid.face + 1, 7):
            qty = max(1, int(self._expected_count(player, face) * 0.75))
            candidate = Bid(quantity=qty, face=face)
            if candidate.is_higher_than(current_bid):
                return candidate

        # Fallback: forced raise
        return Bid(quantity=current_bid.quantity + 1, face=current_bid.face)


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    game = LiarsDice()
    game.play()
