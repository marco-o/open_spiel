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

"""Scopone scientifico known answers, and move for move against OpenSpiel.

Released OpenSpiel has no scopone_scientifico, so the game is in
openspiel_equivalence's NEEDS_REFERENCE_BUILD and the move-for-move check
here runs only when the installed pyspiel has it (an OpenSpiel built from
this repository). SCOPONE_PLAYOUTS overrides its number of playouts.
"""

import os

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as np

from open_spiel.python.jax.games import game as game_lib
from open_spiel.python.jax.games import openspiel_equivalence as equivalence
from open_spiel.python.jax.games import registry
from open_spiel.python.jax.games import scopone_scientifico as scopone

try:
  import pyspiel  # pytype: disable=import-error

  _HAS_GAME = "scopone_scientifico" in pyspiel.registered_names()
except ImportError:
  _HAS_GAME = False

_PLAYOUTS = int(os.environ.get("SCOPONE_PLAYOUTS", "400"))

CONFIG = equivalence.GameConfig(
    "scopone_scientifico",
    playouts=_PLAYOUTS,
    max_steps=scopone.NUM_CARDS + scopone.MAX_GAME_LENGTH,
)

BASTONI, COPPE, DENARI, SPADE = range(4)


def card(suit: int, rank: int) -> int:
  return suit * scopone.NUM_RANKS + rank - 1


def deal_by_suit(game: scopone.ScoponeScientifico) -> scopone.GameState:
  """Seat s holds the whole suit s (card k of the deal goes to seat k % 4)."""
  state = game.new_initial_state()
  for rank in range(1, scopone.NUM_RANKS + 1):
    for seat in range(scopone.NUM_PLAYERS):
      state = game.apply_action(state, jnp.int32(card(seat, rank)))
  return state


def legal(game, state) -> list[int]:
  return np.flatnonzero(np.asarray(game.legal_actions_mask(state))).tolist()


class ScoponeScientificoTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.game = registry.load_game("scopone_scientifico")

  def test_shapes(self):
    self.assertEqual(self.game.num_actions, 80)
    self.assertEqual(self.game.obs_shape, (450,))
    self.assertEqual(self.game.info_state_shape, (3364,))
    self.assertEqual(scopone.NUM_SUM_SETS, 32)

  def test_capture_choice_and_scopa(self):
    game = self.game
    state = deal_by_suit(game)
    self.assertEqual(int(game.current_player(state)), 0)
    # Table 4B 3C 2D AS: nothing can be taken while it is built.
    for c in (card(BASTONI, 4), card(COPPE, 3), card(DENARI, 2),
              card(SPADE, 1)):
      state = game.apply_action(state, jnp.int32(c))
    # 7B takes 4B + 3C or 4B + 2D + AS: 4B is chosen automatically.
    state = game.apply_action(state, jnp.int32(card(BASTONI, 7)))
    self.assertEqual(int(state.pending), card(BASTONI, 7))
    self.assertEqual(
        np.flatnonzero(np.asarray(state.chosen)).tolist(), [card(BASTONI, 4)]
    )
    self.assertEqual(
        legal(game, state),
        [40 + card(COPPE, 3), 40 + card(DENARI, 2)],
    )
    state = game.apply_action(state, jnp.int32(40 + card(DENARI, 2)))
    self.assertEqual(int(state.pending), -1)
    self.assertEqual(
        np.flatnonzero(np.asarray(state.table)).tolist(), [card(COPPE, 3)]
    )
    self.assertEqual(int(game.current_player(state)), 1)
    # P1 leaves AC; P2's 4D takes AC + 3C, the whole table: a scopa.
    state = game.apply_action(state, jnp.int32(card(COPPE, 1)))
    state = game.apply_action(state, jnp.int32(card(DENARI, 4)))
    self.assertFalse(np.asarray(state.table).any())
    self.assertEqual(np.asarray(state.scope).tolist(), [1, 0])

  def test_all_cards_to_one_pair(self):
    # Everyone plays its lowest card: P1 and P3 take everything by rank, a
    # scopa each time but the last: the highest possible score.
    game = self.game
    state = deal_by_suit(game)
    while not bool(game.is_terminal(state)):
      state = game.apply_action(state, jnp.int32(legal(game, state)[0]))
    self.assertEqual(np.asarray(game.team_points(state)).tolist(), [0, 33])
    self.assertEqual(
        np.asarray(game.returns(state)).tolist(), [-33.0, 33.0, -33.0, 33.0]
    )
    self.assertEqual(
        int(game.current_player(state)), game_lib.TERMINAL_PLAYER_ID
    )

  def test_batched_random_hands(self):
    game = self.game
    steps = scopone.NUM_CARDS + scopone.MAX_GAME_LENGTH

    def step(state, key):
      deal = jnp.concatenate([
          game.chance_outcomes(state) > 0,
          jnp.zeros((scopone.NUM_CARDS,), jnp.bool_),
      ])
      mask = jnp.where(
          game.is_chance_node(state), deal, game.legal_actions_mask(state)
      )
      action = jax.random.categorical(key, jnp.where(mask, 0.0, -jnp.inf))
      return game.apply_action(state, action), None

    def playout(key):
      keys = jax.random.split(key, steps)
      state, _ = jax.lax.scan(step, game.new_initial_state(), keys)
      return state

    states = jax.jit(jax.vmap(playout))(jax.random.split(jax.random.key(0), 64))
    self.assertTrue(np.asarray(jax.vmap(game.is_terminal)(states)).all())
    returns = np.asarray(jax.vmap(game.returns)(states))
    np.testing.assert_array_equal(returns.sum(axis=1), 0.0)
    self.assertLessEqual(np.abs(returns).max(), scopone.MAX_POINTS)
    # Every card ends in a pile.
    self.assertTrue((np.asarray(states.pile) >= 0).all())

  @absltest.skipUnless(_HAS_GAME, "the installed pyspiel has no scopone")
  def test_matches_openspiel(self):
    truncated = equivalence.run_playouts(self, [CONFIG])
    self.assertEqual(truncated[CONFIG.game_str], 0)


if __name__ == "__main__":
  absltest.main()
