# Copyright 2026 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The scopone_scientifico adapter: a four-seat table with cards to take.

The view is the record the `scopone_scientifico` client renderer reads:

- `seats`: one entry per seat, in seat order: `seat`, `team` (0 for seats 0
  and 2, 1 for seats 1 and 3) and `cards`, the hand as card codes, or one
  `None` per card the viewer may not see.
- `dealer`: the dealer's seat (3).
- `phase`: "deal", "play", "capture" (the seat to move chooses which table
  cards its played card takes) or "terminal".
- `table`: the cards on the table, as card codes.
- `piles`: one entry per pair: `team`, `cards` (the cards it has taken, as
  card codes) and `scope`. The piles are public: every take is seen.
- `capture`: while a capture is chosen, `{"seat", "card", "chosen"}`: the
  played card and the table cards chosen so far; else None.
- `lastPlay`: the last finished play, `{"seat", "card", "taken", "scopa"}`,
  or None before the first.
- `leftover`: at the end, the table cards given to the last pair to take,
  `{"team", "cards"}`, or None.
- `score`: at the end, one entry per pair: `team`, `scope`, `settebello`,
  `carte`, `denari`, `primiera`, `napoli`, `total`, and the counts behind
  them: `numCards`, `numDenari` and `primieraSum` (a float: the Asso counts
  5.5). None before the end.
- `toMove`: the seat to act, or None.

Card codes are the game's own: the rank ("A", "2".."7", "F" Fante, "C"
Cavallo, "R" Re) then the suit ("B" Bastoni, "C" Coppe, "D" Denari, "S"
Spade), so "7D" is the settebello and "CC" the Cavallo di Coppe.

Each legal action is hinted for the acting seat: a card played is
`{"card": code}`, and a table card to take while choosing a capture is
`{"take": code, "label": text}`. Every play and take is public; the deal
stays hidden.

The game has no Python bindings beyond `pyspiel.State`, so the adapter reads
the state's text (`ToString`), which the engine lays out as:

  P0: <hand>            (one line per seat; "P3 (dealer): <hand>")
  Table: <cards>
  Pile 0 (<n> cards, <k> scope): <cards>      (and Pile 1)
  Capturing with <card>, chosen: <cards>      (only while choosing)
  Plays:
    P0: <card>[ takes <cards>][ SCOPA]        (one line per play)
  Left on table to pair <t>: <cards>          (only at the end)
  Pair 0 (P0+P2): scope <n>, settebello <n>, carte <n> (<cards>),
    denari <n> (<denari>), primiera <n> (<sum>), napoli <n> = <total>
                                              (one line per pair, at the end)

where "-" stands for no cards.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import re

import pyspiel

from open_spiel.python.gui import adapter
from open_spiel.python.gui import contract

GAME = "scopone_scientifico"

Json = contract.JsonValue

_NUM_SEATS = 4
_NUM_TEAMS = 2
_NUM_RANKS = 10
_NUM_CARDS = 40
_DEALER = 3
_FIRST_TAKE = _NUM_CARDS

# The game's numbering: card = suit * 10 + rank - 1.
_RANKS = "A234567FCR"
_SUITS = "BCDS"
_SUIT_NAMES = ("Bastoni", "Coppe", "Denari", "Spade")
_RANK_NAMES = (
    "Asso", "2", "3", "4", "5", "6", "7", "Fante", "Cavallo", "Re"
)

_HAND = re.compile(r"^P(\d)(?: \(dealer\))?: (.*)$")
_PILE = re.compile(r"^Pile (\d) \((\d+) cards, (\d+) scope\): (.*)$")
_CAPTURE = re.compile(r"^Capturing with (\w\w), chosen: (.*)$")
_PLAY = re.compile(r"^  P(\d): (\w\w)(?: takes ([\w ]+?))?( SCOPA)?$")
_LEFTOVER = re.compile(r"^Left on table to pair (\d): (.*)$")
_SCORE = re.compile(
    r"^Pair (\d) \(P\d\+P\d\): scope (\d+), settebello (\d), carte (\d)"
    r" \((\d+)\), denari (\d) \((\d+)\), primiera (\d) \((\d+(?:\.5)?)\),"
    r" napoli (\d+) = (\d+)$"
)


def card_code(card: int) -> str:
  """The code of the card numbered `card`: "7D" for the 7 of Denari."""
  if not 0 <= card < _NUM_CARDS:
    raise ValueError(f"scopone_scientifico: {card} is not a card.")
  return _RANKS[card % _NUM_RANKS] + _SUITS[card // _NUM_RANKS]


def card_name(card: int) -> str:
  """The card's Italian name: "7 di Denari", "Asso di Bastoni"."""
  if not 0 <= card < _NUM_CARDS:
    raise ValueError(f"scopone_scientifico: {card} is not a card.")
  rank = _RANK_NAMES[card % _NUM_RANKS]
  return f"{rank} di {_SUIT_NAMES[card // _NUM_RANKS]}"


def parse_card(code: str) -> int:
  """The card numbered by its code: "7D" is the 7 of Denari."""
  if len(code) != 2 or code[0] not in _RANKS or code[1] not in _SUITS:
    raise ValueError(f"scopone_scientifico: {code!r} is not a card.")
  return _SUITS.index(code[1]) * _NUM_RANKS + _RANKS.index(code[0])


def _parse_cards(text: str) -> list[int]:
  """The cards of a list in the state's text; "-" is no cards."""
  text = text.strip()
  if text == "-":
    return []
  return [parse_card(code) for code in text.split()]


@dataclasses.dataclass
class _Play:
  seat: int
  card: int
  taken: list[int]
  scopa: bool


@dataclasses.dataclass
class _Score:
  scope: int
  settebello: int
  carte: int
  num_cards: int
  denari: int
  num_denari: int
  primiera: int
  primiera_sum: float
  napoli: int
  total: int


class _Parsed:
  """The state's text, read into fields."""

  def __init__(self, text: str):
    self.hands: list[list[int]] = [[] for _ in range(_NUM_SEATS)]
    self.table: list[int] = []
    self.piles: list[list[int]] = [[] for _ in range(_NUM_TEAMS)]
    self.scope = [0] * _NUM_TEAMS
    self.capture: tuple[int, list[int]] | None = None
    self.plays: list[_Play] = []
    self.leftover: tuple[int, list[int]] | None = None
    self.scores: list[_Score | None] = [None] * _NUM_TEAMS
    in_plays = False
    for line in text.splitlines():
      line = line.rstrip()
      if in_plays and line.startswith("  "):
        match = _PLAY.match(line)
        if match is None:
          raise ValueError(f"scopone_scientifico: cannot read {line!r}.")
        self.plays.append(
            _Play(
                seat=int(match[1]),
                card=parse_card(match[2]),
                taken=_parse_cards(match[3]) if match[3] else [],
                scopa=match[4] is not None,
            )
        )
        continue
      in_plays = False
      if line == "Plays:":
        in_plays = True
      elif match := _HAND.match(line):
        self.hands[int(match[1])] = _parse_cards(match[2])
      elif line.startswith("Table: "):
        self.table = _parse_cards(line[len("Table: "):])
      elif match := _PILE.match(line):
        team = int(match[1])
        self.piles[team] = _parse_cards(match[4])
        self.scope[team] = int(match[3])
      elif match := _CAPTURE.match(line):
        self.capture = (parse_card(match[1]), _parse_cards(match[2]))
      elif match := _LEFTOVER.match(line):
        self.leftover = (int(match[1]), _parse_cards(match[2]))
      elif match := _SCORE.match(line):
        self.scores[int(match[1])] = _Score(
            scope=int(match[2]),
            settebello=int(match[3]),
            carte=int(match[4]),
            num_cards=int(match[5]),
            denari=int(match[6]),
            num_denari=int(match[7]),
            primiera=int(match[8]),
            primiera_sum=float(match[9]),
            napoli=int(match[10]),
            total=int(match[11]),
        )
      elif line:
        raise ValueError(f"scopone_scientifico: cannot read {line!r}.")


def _codes(cards: Sequence[int]) -> list[Json]:
  return [card_code(card) for card in cards]


def _names(cards: Sequence[int]) -> str:
  return ", ".join(card_name(card) for card in cards)


def _check_game(state: pyspiel.State) -> None:
  if state.get_game().get_type().short_name != GAME:
    raise ValueError("The scopone_scientifico adapter was given another game.")


def _action_text(state: pyspiel.State, action: int) -> str:
  """A play or a take, as a button or a history row names it.

  It says what the action takes, read from the state after it: "Play 6 di
  Coppe, takes 2 di Spade, 4 di Bastoni", "Take 4 di Coppe (choose more)".
  """
  if not 0 <= action < _FIRST_TAKE + _NUM_CARDS:
    raise ValueError(f"scopone_scientifico: {action} is not an action.")
  after = _Parsed(str(state.child(action)))
  play = None if after.capture is not None else after.plays[-1]
  scopa = " - SCOPA!" if play is not None and play.scopa else ""
  if action < _NUM_CARDS:
    text = f"Play {card_name(action)}"
    if play is None:
      return f"{text} (choose what to take)"
    if play.taken:
      return f"{text}, takes {_names(play.taken)}{scopa}"
    return text
  if play is None:
    return f"Take {card_name(action - _FIRST_TAKE)} (choose more)"
  return f"Take {_names(play.taken)}{scopa}"


class ScoponeScientificoAdapter(adapter.Adapter):
  """Presents a scopone scientifico hand to one viewer."""

  renderer = "scopone_scientifico"

  def present(
      self, state: pyspiel.State, viewpoint: adapter.Viewpoint
  ) -> dict[str, Json]:
    """The table, holding only the hands the viewer may see."""
    _check_game(state)
    parsed = _Parsed(str(state))
    player = state.current_player()
    to_move = int(player) if 0 <= player < _NUM_SEATS else None

    seats: list[Json] = []
    for seat in range(_NUM_SEATS):
      hand = parsed.hands[seat]
      cards: list[Json] = (
          _codes(hand)
          if viewpoint.sees_private(seat)
          else [None] * len(hand)
      )
      seats.append({"seat": seat, "team": seat % _NUM_TEAMS, "cards": cards})

    if state.is_terminal():
      phase = "terminal"
    elif state.is_chance_node():
      phase = "deal"
    elif parsed.capture is not None:
      phase = "capture"
    else:
      phase = "play"

    capture: Json = None
    if parsed.capture is not None:
      card, chosen = parsed.capture
      capture = {"seat": to_move, "card": card_code(card),
                 "chosen": _codes(chosen)}

    last_play: Json = None
    if parsed.plays:
      play = parsed.plays[-1]
      last_play = {
          "seat": play.seat,
          "card": card_code(play.card),
          "taken": _codes(play.taken),
          "scopa": play.scopa,
      }

    leftover: Json = None
    if parsed.leftover is not None:
      team, cards_left = parsed.leftover
      leftover = {"team": team, "cards": _codes(cards_left)}

    score: Json = None
    if state.is_terminal():
      score = []
      for team, s in enumerate(parsed.scores):
        if s is None:
          raise ValueError("scopone_scientifico: the final score is missing.")
        score.append({
            "team": team,
            "scope": s.scope,
            "settebello": s.settebello,
            "carte": s.carte,
            "denari": s.denari,
            "primiera": s.primiera,
            "napoli": s.napoli,
            "total": s.total,
            "numCards": s.num_cards,
            "numDenari": s.num_denari,
            "primieraSum": s.primiera_sum,
        })

    return {
        "seats": seats,
        "dealer": _DEALER,
        "phase": phase,
        "table": _codes(parsed.table),
        "piles": [
            {"team": team, "cards": _codes(parsed.piles[team]),
             "scope": parsed.scope[team]}
            for team in range(_NUM_TEAMS)
        ],
        "capture": capture,
        "lastPlay": last_play,
        "leftover": leftover,
        "score": score,
        "toMove": to_move,
    }

  def describe_actions(
      self,
      state: pyspiel.State,
      actions: Sequence[int],
      viewpoint: adapter.Viewpoint,
  ) -> Mapping[int, Json]:
    """A hand card to press for each play; a table card for each take."""
    del viewpoint  # The actions are the acting seat's, whom it may see.
    _check_game(state)
    hints: dict[int, Json] = {}
    for action in actions:
      if 0 <= action < _NUM_CARDS:
        hints[action] = {"card": card_code(action)}
      elif _FIRST_TAKE <= action < _FIRST_TAKE + _NUM_CARDS:
        hints[action] = {
            "take": card_code(action - _FIRST_TAKE),
            "label": _action_text(state, action),
        }
      else:
        raise ValueError(f"scopone_scientifico: {action} is not an action.")
    return hints

  def public_action_label(
      self, state: pyspiel.State, action: int
  ) -> str | None:
    """Every play and take is public; the deal stays hidden."""
    if state.current_player() == pyspiel.PlayerId.CHANCE:
      return None
    return _action_text(state, action)


ADAPTER = ScoponeScientificoAdapter()
