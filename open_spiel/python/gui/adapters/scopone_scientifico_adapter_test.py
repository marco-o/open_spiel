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

"""Tests for the scopone_scientifico adapter."""

import collections
import json
import random

from absl.testing import absltest

import pyspiel

from open_spiel.python.gui import adapter
from open_spiel.python.gui.adapters import scopone_scientifico_adapter

_ORACLE = adapter.Viewpoint(seat=None, omniscient=True)
_SPECTATOR = adapter.Viewpoint(seat=None, omniscient=False)
_SEATS = tuple(
    adapter.Viewpoint(seat=seat, omniscient=False) for seat in range(4)
)
_ADAPTER = scopone_scientifico_adapter.ADAPTER
_GAME = "scopone_scientifico"
_GAMES = 40


def _card(suit: int, rank: int) -> int:
  return suit * 10 + rank - 1


_BASTONI, _COPPE, _DENARI, _SPADE = range(4)


def _states(seed: int):
  """Every state of one seeded random hand, the first included."""
  state = pyspiel.load_game(_GAME).new_initial_state()
  rng = random.Random(seed)
  yield state
  while not state.is_terminal():
    state = state.child(rng.choice(state.legal_actions()))
    yield state


def _deal_by_suit() -> pyspiel.State:
  """P0 holds Bastoni, P1 Coppe, P2 Denari, P3 Spade (card k to seat k % 4)."""
  state = pyspiel.load_game(_GAME).new_initial_state()
  for rank in range(1, 11):
    for seat in range(4):
      state.apply_action(_card(seat, rank))
  return state


class ScoponeScientificoAdapterTest(absltest.TestCase):

  def test_card_codes_and_names(self):
    code = scopone_scientifico_adapter.card_code
    name = scopone_scientifico_adapter.card_name
    self.assertEqual(code(_card(_BASTONI, 1)), "AB")
    self.assertEqual(code(_card(_DENARI, 7)), "7D")
    self.assertEqual(code(_card(_COPPE, 9)), "CC")
    self.assertEqual(code(_card(_SPADE, 10)), "RS")
    self.assertEqual(name(_card(_DENARI, 7)), "7 di Denari")
    self.assertEqual(name(_card(_BASTONI, 1)), "Asso di Bastoni")
    self.assertEqual(name(_card(_COPPE, 8)), "Fante di Coppe")
    for card in range(40):
      self.assertEqual(scopone_scientifico_adapter.parse_card(code(card)), card)

  def test_views_hide_other_hands(self):
    phases = set()
    for seed in range(_GAMES):
      for state in _states(seed):
        oracle = _ADAPTER.present(state, _ORACLE)
        phases.add(oracle["phase"])
        json.dumps(oracle)
        for seat, viewpoint in enumerate(_SEATS):
          view = _ADAPTER.present(state, viewpoint)
          for entry in view["seats"]:
            full = oracle["seats"][entry["seat"]]["cards"]
            if entry["seat"] == seat:
              self.assertEqual(entry["cards"], full)
            else:
              self.assertEqual(entry["cards"], [None] * len(full))
          # Everything but the hands is public.
          for key in ("table", "piles", "capture", "lastPlay", "score"):
            self.assertEqual(view[key], oracle[key])
        spectator = _ADAPTER.present(state, _SPECTATOR)
        for entry in spectator["seats"]:
          self.assertTrue(all(card is None for card in entry["cards"]))
    self.assertEqual(phases, {"deal", "play", "capture", "terminal"})

  def test_every_dealt_card_is_in_one_place(self):
    for seed in range(_GAMES):
      for state in _states(seed):
        if state.is_chance_node():
          continue
        view = _ADAPTER.present(state, _ORACLE)
        places = [c for entry in view["seats"] for c in entry["cards"]]
        places += view["table"]
        places += [c for pile in view["piles"] for c in pile["cards"]]
        if view["capture"] is not None:
          places.append(view["capture"]["card"])
        counts = collections.Counter(places)
        self.assertLen(counts, 40)
        self.assertEqual(set(counts.values()), {1})
        if view["phase"] == "terminal":
          self.assertEqual(view["table"], [])
          self.assertEqual(sum(len(p["cards"]) for p in view["piles"]), 40)

  def test_final_score_matches_returns(self):
    for seed in range(_GAMES):
      *_, state = _states(seed)
      view = _ADAPTER.present(state, _ORACLE)
      score = view["score"]
      self.assertLen(score, 2)
      returns = state.returns()
      self.assertEqual(score[0]["total"] - score[1]["total"], returns[0])
      for entry in score:
        parts = ("scope", "settebello", "carte", "denari", "primiera",
                 "napoli")
        self.assertEqual(sum(entry[p] for p in parts), entry["total"])
        self.assertEqual(entry["scope"], view["piles"][entry["team"]]["scope"])
        self.assertEqual(
            entry["numCards"], len(view["piles"][entry["team"]]["cards"])
        )
      self.assertIsNone(view["toMove"])

  def test_hints_cover_every_legal_action(self):
    for seed in range(_GAMES):
      for state in _states(seed):
        if state.is_terminal() or state.is_chance_node():
          continue
        actions = state.legal_actions()
        hints = _ADAPTER.describe_actions(state, actions, _ORACLE)
        self.assertCountEqual(hints.keys(), actions)
        view = _ADAPTER.present(state, _ORACLE)
        hand = view["seats"][view["toMove"]]["cards"]
        for hint in hints.values():
          if "card" in hint:
            self.assertEqual(view["phase"], "play")
            self.assertIn(hint["card"], hand)
          else:
            self.assertEqual(view["phase"], "capture")
            self.assertIn(hint["take"], view["table"])
            self.assertTrue(hint["label"].startswith("Take "))
        for action in actions:
          self.assertIsNotNone(_ADAPTER.public_action_label(state, action))

  def test_deal_is_hidden(self):
    state = pyspiel.load_game(_GAME).new_initial_state()
    self.assertIsNone(_ADAPTER.public_action_label(state, 0))

  def test_choosing_a_capture(self):
    state = _deal_by_suit()
    # Table 4B 3C 2D AS: no card can be taken while it is built.
    for card in (_card(_BASTONI, 4), _card(_COPPE, 3), _card(_DENARI, 2),
                 _card(_SPADE, 1)):
      state.apply_action(card)
    view = _ADAPTER.present(state, _SEATS[0])
    self.assertEqual(view["phase"], "play")
    self.assertEqual(view["table"], ["4B", "3C", "2D", "AS"])
    self.assertEqual(view["toMove"], 0)
    # 6B takes 4B + 2D or 3C + 2D + AS.
    six = _card(_BASTONI, 6)
    self.assertEqual(
        _ADAPTER.public_action_label(state, six),
        "Play 6 di Bastoni (choose what to take)",
    )
    state.apply_action(six)
    view = _ADAPTER.present(state, _SEATS[1])
    self.assertEqual(view["phase"], "capture")
    self.assertEqual(
        view["capture"], {"seat": 0, "card": "6B", "chosen": []}
    )
    hints = _ADAPTER.describe_actions(state, state.legal_actions(), _ORACLE)
    self.assertEqual(
        list(hints.values()),
        [
            {"take": "4B", "label": "Take 4 di Bastoni, 2 di Denari"},
            {
                "take": "3C",
                "label": "Take 3 di Coppe, 2 di Denari, Asso di Spade",
            },
        ],
    )
    state.apply_action(40 + _card(_COPPE, 3))
    view = _ADAPTER.present(state, _ORACLE)
    self.assertEqual(view["phase"], "play")
    self.assertIsNone(view["capture"])
    self.assertEqual(view["table"], ["4B"])
    self.assertEqual(
        view["lastPlay"],
        {"seat": 0, "card": "6B", "taken": ["3C", "2D", "AS"],
         "scopa": False},
    )
    self.assertEqual(view["piles"][0]["cards"], ["6B", "3C", "2D", "AS"])
    self.assertEqual(view["toMove"], 1)

  def test_scopa_label(self):
    state = _deal_by_suit()
    state.apply_action(_card(_BASTONI, 1))  # P0 leaves AB on the table
    label = _ADAPTER.public_action_label(state, _card(_COPPE, 1))
    self.assertEqual(label, "Play Asso di Coppe, takes Asso di Bastoni"
                     " - SCOPA!")
    state.apply_action(_card(_COPPE, 1))
    view = _ADAPTER.present(state, _ORACLE)
    self.assertTrue(view["lastPlay"]["scopa"])
    self.assertEqual(view["piles"][1]["scope"], 1)
    self.assertEqual(view["table"], [])


if __name__ == "__main__":
  absltest.main()
