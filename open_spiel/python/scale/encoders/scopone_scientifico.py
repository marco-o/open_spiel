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

"""Scopone scientifico encoders over the envs.scopone_scientifico InfoState.

``scopone_scientifico_info_state`` is OpenSpiel's information-state tensor,
f32[3364], and ``scopone_scientifico_observation`` its observation tensor,
f32[450] (the games package's scopone_scientifico module doc for both
layouts), each rebuilt from one seat's InfoState; they equal those tensors on
every player node of random games (encoders/tests/
scopone_scientifico_encoders_test.py, against the JAX game and pyspiel).
"""

import jax
import jax.numpy as jnp

from open_spiel.python.jax.games import scopone_scientifico as game
from open_spiel.python.scale.encoders import registry
from open_spiel.python.scale.envs import scopone_scientifico

F32 = jnp.float32
I32 = jnp.int32
INFO_STATE_NAME = "scopone_scientifico_info_state"
OBSERVATION_NAME = "scopone_scientifico_observation"
N_CARD = game.NUM_CARDS
N_PLAYER = game.NUM_PLAYERS


def _plays(info):
  """bool[40, 40]: the cards played by each seat relative to the viewer.

  Play k was seat k % 4's (seat 0 plays first, one card per turn); a pending
  card was played by the seat to move.

  Args:
    info: one seat's InfoState.

  Returns:
    played_by[rel, card].
  """
  seat = info["seat"].astype(I32)
  n = info["n_plays"].astype(I32)
  k = jnp.arange(N_CARD)
  rel = (k % N_PLAYER - seat) % N_PLAYER
  card = jnp.where(k < n, info["play_card"].astype(I32), N_CARD)
  played = jnp.zeros((N_PLAYER, N_CARD), jnp.bool_)
  played = played.at[rel, card].set(True, mode="drop")
  pending = info["pending"].astype(I32)
  pending_rel = (info["to_move"].astype(I32) - seat) % N_PLAYER
  return played.at[pending_rel, jnp.where(pending >= 0, pending, N_CARD)].set(
      True, mode="drop"
  )


def info_state(info) -> jax.Array:
  """OpenSpiel's scopone_scientifico information-state tensor.

  Args:
    info: one seat's InfoState (envs.scopone_scientifico).

  Returns:
    f32[3364].
  """
  seat = info["seat"].astype(I32)
  slots = jnp.arange(N_CARD) < info["n_plays"].astype(I32)
  play_cards = jax.nn.one_hot(
      jnp.where(slots, info["play_card"].astype(I32), -1), N_CARD, dtype=F32
  )
  play_taken = (info["play_taken"] & slots[:, None]).astype(F32)
  plays = jnp.concatenate([play_cards, play_taken], axis=1).reshape(-1)
  return jnp.concatenate([
      jax.nn.one_hot(seat, N_PLAYER, dtype=F32),
      info["dealt"].astype(F32),
      info["hand"].astype(F32),
      plays,
      jax.nn.one_hot(info["pending"].astype(I32), N_CARD, dtype=F32),
      info["chosen"].astype(F32),
  ])


def observation(info) -> jax.Array:
  """OpenSpiel's scopone_scientifico observation tensor.

  Args:
    info: one seat's InfoState (envs.scopone_scientifico).

  Returns:
    f32[450].
  """
  seat = info["seat"].astype(I32)
  team = seat % game.NUM_TEAMS
  to_move = info["to_move"].astype(I32)
  rel_to_move = jnp.where(to_move < 0, -1, (to_move - seat) % N_PLAYER)
  pile = info["pile"].astype(I32)
  scope = info["scope"].astype(I32)
  cap = game.MAX_SCOPE_ONE_HOT - 1
  last = info["last_taker"].astype(I32)
  last_rel = jnp.where(last < 0, -1, jnp.where(last == team, 0, 1))
  return jnp.concatenate([
      jax.nn.one_hot(seat, N_PLAYER, dtype=F32),
      jax.nn.one_hot(rel_to_move, N_PLAYER, dtype=F32),
      info["hand"].astype(F32),
      info["table"].astype(F32),
      (pile == team).astype(F32),
      (pile == 1 - team).astype(F32),
      _plays(info).reshape(-1).astype(F32),
      jax.nn.one_hot(info["pending"].astype(I32), N_CARD, dtype=F32),
      info["chosen"].astype(F32),
      jax.nn.one_hot(
          jnp.minimum(scope[team], cap), game.MAX_SCOPE_ONE_HOT, dtype=F32
      ),
      jax.nn.one_hot(
          jnp.minimum(scope[1 - team], cap), game.MAX_SCOPE_ONE_HOT, dtype=F32
      ),
      jax.nn.one_hot(last_rel, game.NUM_TEAMS, dtype=F32),
  ])


INFO_STATE = registry.register(
    registry.Encoder(
        name=INFO_STATE_NAME,
        game=scopone_scientifico.ScoponeScientificoEnv.name,
        shape=(game.INFO_STATE_SIZE,),
        dtype=F32,
        fn=info_state,
        reference="OpenSpiel scopone_scientifico information_state_tensor",
    )
)

OBSERVATION = registry.register(
    registry.Encoder(
        name=OBSERVATION_NAME,
        game=scopone_scientifico.ScoponeScientificoEnv.name,
        shape=(game.OBS_SIZE,),
        dtype=F32,
        fn=observation,
        reference="OpenSpiel scopone_scientifico observation_tensor",
    )
)
