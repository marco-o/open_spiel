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

"""Scopone scientifico Env over the JAX engine `scopone_scientifico`.

Seats 0..3 in two pairs ({0, 2} against {1, 3}), 80 actions with OpenSpiel's
ids (0..39 cards, to deal or play; 40 + card takes that table card while a
capture is chosen), zero-sum returns: each pair's points minus the other's.
One hand is one episode: chance deals the 40 cards (card k to seat k % 4),
then 40 plays, each followed by up to four capture choices. The rules are
OpenSpiel's scopone_scientifico (the games package's scopone_scientifico
module doc); the game has no parameters, so the env has no options.

INFOSTATE. One seat's view, a dict with these keys and dtypes
(``info_template``):

  seat         int8          the observing seat
  dealt        bool[40]      the cards dealt to the seat
  hand         bool[40]      the cards the seat holds now
  play_card    int8[40]      the card of each finished play, in order; -1 pad
  play_taken   bool[40, 40]  the cards each finished play took
  n_plays      int8          the finished plays (play k was seat k % 4's)
  pending      int8          the card whose capture is being chosen, else -1
  chosen       bool[40]      the cards chosen so far for that capture
  table        bool[40]      the cards on the table
  pile         int8[40]      the pair that took each card, -1 for none
  scope        int8[2]       each pair's scope
  last_taker   int8          the last pair to take, -1 before the first
  to_move      int8          the seat to move, -1 at a chance or terminal node

The first eight keys are what OpenSpiel's information-state tensor holds;
the last five follow from them (every play and take is public) and are
there so encoders need not replay the plays. The encoder
``scopone_scientifico_info_state`` (encoders.scopone_scientifico) rebuilds
OpenSpiel's information-state tensor from it bit for bit and
``scopone_scientifico_observation`` its observation tensor. The other
hands are never in it. ``labels`` carries the deal (``deal_owner``, the seat
dealt each card). Every action is public. ``world_from_info`` is None;
``hide_hidden_cards`` is the privacy hook.

SIDES. The two pairs (``Sides.partnerships(4, 2, constant_sum=True)``:
{0, 2} and {1, 3}); a side's return is its seats'.

RULES IDENTITY. Declared (``declared_rules_sha``): the sha256 over canonical
JSON of RULES, so the hash names OpenSpiel's scopone_scientifico, not a
source file. The engine is checked move for move against OpenSpiel's
(open_spiel/python/jax/games/scopone_scientifico_test.py,
envs/tests/scopone_scientifico_test.py).

SERVING. Served (envs.registry) by a pyspiel that has the game (one built
from this repository; released OpenSpiel has none); a pyspiel history is the
raw history.
"""

import hashlib
import json
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from open_spiel.python.jax.games import scopone_scientifico as scopone
from open_spiel.python.scale.core import sides as sides_lib
from open_spiel.python.scale.envs import jax_game_env

NUM_CARDS = scopone.NUM_CARDS
NUM_ACTIONS = scopone.NUM_DISTINCT_ACTIONS
NUM_PLAYERS = scopone.NUM_PLAYERS
NUM_TEAMS = scopone.NUM_TEAMS
#: The most player decisions in a hand (OpenSpiel's MaxGameLength).
MAX_LEN = scopone.MAX_GAME_LENGTH
RULES = {
    "schema": "scopone-scientifico-rules/1",
    "engine": "open_spiel scopone_scientifico (scopone_scientifico.cc)",
    "game": "scopone_scientifico",
    "capture": (
        "equal rank first, else a chosen set of table cards summing to the "
        "rank, else the card stays; the capture is chosen card by card in "
        "increasing card id; no scopa on the last play; table to last taker"
    ),
    "scoring": (
        "scope, settebello, carte > 20, denari > 5, primiera (best <= 7 per "
        "suit, Asso 5.5), napoli (Asso-2-3 of Denari and the unbroken run); "
        "returns are the pair difference"
    ),
}
#: {0, 2} against {1, 3}, zero-sum.
SIDES = sides_lib.Sides.partnerships(NUM_PLAYERS, 2, constant_sum=True)


def rules_sha() -> str:
  """The declared rules identity of scopone scientifico (module doc).

  Returns:
    The sha256 hex digest of RULES as canonical JSON.
  """
  return hashlib.sha256(
      json.dumps(RULES, sort_keys=True, separators=(",", ":")).encode()
  ).hexdigest()


def info_template() -> dict[str, np.ndarray]:
  """One seat's InfoState (unbatched) as zero arrays of its shapes and dtypes.

  Returns:
    {key: zero array}.
  """
  return {
      "seat": np.zeros((), np.int8),
      "dealt": np.zeros((NUM_CARDS,), np.bool_),
      "hand": np.zeros((NUM_CARDS,), np.bool_),
      "play_card": np.full((NUM_CARDS,), -1, np.int8),
      "play_taken": np.zeros((NUM_CARDS, NUM_CARDS), np.bool_),
      "n_plays": np.zeros((), np.int8),
      "pending": np.full((), -1, np.int8),
      "chosen": np.zeros((NUM_CARDS,), np.bool_),
      "table": np.zeros((NUM_CARDS,), np.bool_),
      "pile": np.full((NUM_CARDS,), -1, np.int8),
      "scope": np.zeros((NUM_TEAMS,), np.int8),
      "last_taker": np.full((), -1, np.int8),
      "to_move": np.full((), -1, np.int8),
  }


class ScoponeScientificoEnv(jax_game_env.JaxGameEnv):
  """Scopone scientifico: 4 seats in 2 pairs, 80 actions (module doc)."""

  name = "scopone_scientifico"
  max_len = MAX_LEN
  zero_sum = True
  sides = SIDES

  def __init__(self, **options):
    if options:
      raise TypeError(
          f"scopone_scientifico has no options, got {sorted(options)}"
      )
    self.options = {}
    super().__init__(scopone.ScoponeScientifico())
    assert self.num_players == NUM_PLAYERS and self.num_actions == NUM_ACTIONS
    assert self.max_chance_outcomes == NUM_CARDS

  @property
  def declared_rules_sha(self) -> str:
    """The rules identity: rules_sha (module doc)."""
    return rules_sha()

  def terminal(self, s: scopone.GameState) -> jax.Array:
    """Whether the hand is over (the state has no is_terminal field).

    Args:
      s: The state.

    Returns:
      bool.
    """
    return jnp.asarray(self.game.is_terminal(s), jnp.bool_)

  def info_state(self, s: scopone.GameState, seat) -> dict[str, jax.Array]:
    """One seat's InfoState (module doc, INFOSTATE).

    Args:
      s: The state.
      seat: The observing seat.

    Returns:
      {key: array}.
    """
    seat = jnp.asarray(seat, jnp.int32)
    i8 = lambda x: jnp.asarray(x, jnp.int8)
    dealt = s.owner == seat
    slots = jnp.arange(NUM_CARDS) < s.n_plays
    terminal = self.game.is_terminal(s)
    dealing = self.game.is_chance_node(s)
    return {
        "seat": i8(seat),
        "dealt": dealt,
        "hand": dealt & ~s.played,
        "play_card": i8(jnp.where(slots, s.play_card, -1)),
        "play_taken": s.play_taken & slots[:, None],
        "n_plays": i8(s.n_plays),
        "pending": i8(s.pending),
        "chosen": s.chosen,
        "table": s.table,
        "pile": i8(s.pile),
        "scope": i8(s.scope),
        "last_taker": i8(s.last_taker),
        "to_move": i8(jnp.where(terminal | dealing, -1, s.current_player)),
    }

  def labels(self, s: scopone.GameState, seat) -> Mapping[str, jax.Array]:
    """The hidden-information labels: the deal.

    Args:
      s: The state.
      seat: Unused (the labels are the same for every seat).

    Returns:
      {"deal_owner": int8[40]}, the seat dealt each card (-1 before).
    """
    del seat
    return {"deal_owner": s.owner.astype(jnp.int8)}


def hide_hidden_cards(
    env: ScoponeScientificoEnv, s: scopone.GameState, seat, key
) -> scopone.GameState:
  """Privacy hook (check_env and the privacy tests).

  Re-deals what `seat` cannot see: the cards the other seats still hold are
  shuffled among them, each seat keeping its count. Played cards stay with
  the seat that played them (every play is public).

  Args:
    env: Unused.
    s: The state.
    seat: The seat whose view is kept.
    key: The PRNG key of the shuffle.

  Returns:
    The state with the hidden cards re-dealt.
  """
  del env
  seat = jnp.asarray(seat, jnp.int32)
  idx = jnp.arange(NUM_CARDS, dtype=jnp.int32)
  owner = s.owner.astype(jnp.int32)
  hidden = (owner >= 0) & (owner != seat) & ~s.played
  src = jnp.argsort(jnp.where(hidden, idx, NUM_CARDS + idx))
  u = jax.random.uniform(key, (NUM_CARDS,), dtype=jnp.float32)
  dst = jnp.argsort(jnp.where(hidden, u, 2.0 + idx.astype(jnp.float32)))
  return s._replace(owner=s.owner.at[dst].set(s.owner[src]))


def options_check(kw: Mapping[str, Any]) -> dict[str, Any]:
  """The canonical options of an EnvSpec (envs.registry canon): none.

  Args:
    kw: The options.

  Returns:
    {}.

  Raises:
    TypeError: any option is given.
  """
  if kw:
    raise TypeError(f"scopone_scientifico has no options, got {sorted(kw)}")
  return {}
