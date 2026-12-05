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

"""A greedy scopone scientifico player and the reference eval against it.

The greedy player plays from its own seat's InfoState only:
  * on a play, the hand card whose best capture is worth most (each card
    taken and the played card itself scored by CARD_VALUE, plus SCOPA_BONUS
    when the capture clears the table); with no capture in hand, it
    discards the hand card of least CARD_VALUE;
  * while a capture is chosen, the legal table card of most CARD_VALUE.
CARD_VALUE: 1 a card, +0.5 a denari, +0.3 a seven, +2 the settebello.
Ties go to the lowest action id, so the player is deterministic. Against two
uniform-random seats it scores about +8.9 points a hand.

The eval "scopone_scientifico.greedy" seats an entrant's pair (argmax)
against a greedy pair on duplicate deals, the payoff the entrant pair's
points minus the greedy pair's per hand (-33..33):

  runner.InLoopEval("scopone_scientifico.greedy", every=..., deals=...)
  python -m open_spiel.python.scale.examples.play_checkpoints \
      --a=<run dir> --b=arch:scopone_scientifico.greedy ...
"""

import jax
import jax.numpy as jnp

from open_spiel.python.jax.games import scopone_scientifico as game
from open_spiel.python.scale.core import types
from open_spiel.python.scale.eval import match
from open_spiel.python.scale.eval import registry as eval_registry
from open_spiel.python.scale.policies import fixed_action
from open_spiel.python.scale.policies import registry

ARCH = "scopone_scientifico.greedy"
EVAL_NAME = "scopone_scientifico.greedy"
NUM_CARDS = game.NUM_CARDS
NUM_ACTIONS = game.NUM_DISTINCT_ACTIONS
SCOPA_BONUS = 5.0
#: Above any discard score, so a capture always beats a discard.
CAPTURE_OFFSET = 10.0


def _card_value() -> jax.Array:
  ids = jnp.arange(NUM_CARDS)
  suit, rank = ids // game.NUM_RANKS, ids % game.NUM_RANKS + 1
  denari = suit == game.DENARI
  return (
      1.0
      + 0.5 * denari
      + 0.3 * (rank == 7)
      + 2.0 * (denari & (rank == 7))
  ).astype(jnp.float32)


def action_scores(info) -> jax.Array:
  """f32[80]: the greedy score of every action for ONE seat's InfoState.

  Args:
    info: one unbatched InfoState (envs.scopone_scientifico).

  Returns:
    f32[80]: plays (0..39) then takes (40..79); the player argmaxes it over
    the legal actions.
  """
  value = _card_value()
  table = jnp.asarray(info["table"])

  def play(card):
    valid, sets = game._options(table, card)  # pylint: disable=protected-access
    gain = jnp.where(valid, (sets * value).sum(-1) + value[card], 0.0).max()
    clears = jnp.all(sets == table[None, :], axis=-1)
    scopa = jnp.any(valid & clears) * SCOPA_BONUS
    return jnp.where(gain > 0, gain + scopa + CAPTURE_OFFSET, -value[card])

  plays = jax.vmap(play)(jnp.arange(NUM_CARDS))
  return jnp.concatenate([plays, value])


def actions(info, legal_mask) -> jax.Array:
  """i32[B]: the greedy action of each row of a batched InfoState."""
  scores = jax.vmap(action_scores)(info)
  return jnp.argmax(jnp.where(legal_mask, scores, -jnp.inf), axis=-1)


class GreedyPolicy(types.Policy):
  """The greedy player (module doc). Stateless; params {}; carry ()."""

  ARCH = ARCH
  decider = "scripted"

  def __init__(self):
    self.spec = types.PolicySpec(
        game="scopone_scientifico",
        obs_format="none",
        num_actions=NUM_ACTIONS,
        num_players=game.NUM_PLAYERS,
        stateful=False,
        capability=types.Capability.NATIVE_JAX,
        framework="jax",
        arch_name=self.ARCH,
        arch_kwargs={},
    )

  def init_params(self, key=None):
    del key
    return {}

  def encode(self, info):
    return fixed_action.empty_features(info)

  def init_carry(self, params, batch, seat, key):
    del params, batch, seat, key
    return ()

  def observe(self, params, carry, step):
    del params, step
    return carry

  def evaluate(self, params, carry, step, key):
    """One-hot greedy actions on the rows with a legal action."""
    del params, carry, key
    legal = step.legal_mask
    return fixed_action.one_hot_output(
        actions(step.info, legal),
        legal.any(axis=-1),
        NUM_ACTIONS,
        game.NUM_PLAYERS,
    )


registry.register(ARCH, GreedyPolicy)


def greedy_entrant() -> match.Entrant:
  """The greedy player as an entrant."""
  return match.Entrant("scopone_greedy", GreedyPolicy(), {}, types.ARGMAX)


def evaluator(env, mesh=None, *, name: str = EVAL_NAME) -> match.Evaluator:
  """The Evaluator of an entrant's pair against a greedy pair.

  Args:
    env: a ScoponeScientificoEnv.
    mesh: the device mesh, or None.
    name: the evaluation name.

  Returns:
    The Evaluator.
  """
  if env.name != "scopone_scientifico":
    raise TypeError(f"the scopone greedy eval plays scopone, got {env.name}")
  return match.Evaluator(
      env,
      match.EvaluatorConfig(name=name, reference=greedy_entrant),
      mesh=mesh,
  )


eval_registry.register(EVAL_NAME, evaluator)
