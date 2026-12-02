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

r"""Scopone scientifico from scratch: one move transformer on all four seats.

OpenSpiel's scopone_scientifico (envs.scopone_scientifico, no options), two
pairs of two. One shared network plays every seat from that seat's own view
(partners share no hidden information), in pure self-play
(configs.recipes.ppo_magnet_self_play): no pool, no snapshot, no fixed
opponent.

  python -m open_spiel.python.scale.train \
      --config=scopone_scientifico_move_transformer_self_play \
      --checkpoint_dir=/tmp/scopone_move_transformer

A smoke run on a CPU:

  python -m open_spiel.python.scale.train \
      --config=scopone_scientifico_move_transformer_self_play \
      --checkpoint_dir=/tmp/smt_smoke --num_updates=2 --num_envs=8 \
      --num_steps=16 --set=learner.learner.minibatch_size=64 \
      --set=learner.learner.sgd_steps=2 --set=eval.0.deals=4

The recipe:
  * reward: the env's returns, which are already the pair's (its points
    minus the other pair's, for both partners), so the loss's seat credit is
    the pair's; the value predicts it over VALUE_SCALE (4: most hands end
    within a few points, the extremes are +-33).
  * network: catalog "scopone_scientifico_card_move_transformer_bf16"
    (depth 8, 8 heads, D = 384, FFN 4D; bf16 matmuls, f32 params) over the
    card planes encoders.scopone_scientifico_card_planes [39, 80], one token
    per action: 40 tokens play a hand card, 40 take a table card while a
    capture is chosen; every move a token key dotted with the decision
    token's query; the value head's kernel and bias drawn from U(+-1/sqrt(D))
    (VALUE_INIT) and each attention head's keys centred over the tokens
    (CENTER_KEYS).
  * learner: configs.recipes.ppo_magnet_config: PPO-clip 0.2 on raw
    advantages + 0.1 KL to the behaviour policy + an annealed uniform-magnet
    KL + value MSE, no entropy bonus; GAE(0.5) / TD(0.8), gamma 1; one epoch
    of SGD_STEPS (64) minibatches of at most 4,096 plies; n = the update
    throughout. A seat's value is trained on its own decisions only (no
    waiting rows).
  * rollout: NUM_ENVS (4,096) tables x NUM_STEPS (90) plies per update,
    every seat a perspective seat (16,384 batch rows); a hand is 40 plays
    plus a few capture choices, so about two hands per table per update and
    a quarter of each row's plies are its decisions (about 92,000 per seat
    row block, under 64 x 4,096).
  * length: NUM_UPDATES (3,000) updates; a keep every KEEP_EVERY (100).
  * in-run tracking eval: vs_uniform every UNIFORM_EVERY updates (the
    learner's pair against two uniform-random seats).

Every in-run number is TRACKING tier.
"""

import dataclasses

from open_spiel.python.scale.configs import recipes
from open_spiel.python.scale.encoders import (
    scopone_scientifico_card_planes as planes,
)
from open_spiel.python.scale.envs import scopone_scientifico
from open_spiel.python.scale.league import config_common as common
from open_spiel.python.scale.league import runner
from open_spiel.python.scale.networks import card_move_transformer
from open_spiel.python.scale.networks import catalog

NAME = "scopone_scientifico_move_transformer_self_play"
NETWORK = "scopone_scientifico_card_move_transformer_bf16"
NUM_ENVS = 4096
#: Plies per update: a hand is about 43 decisions plus its terminal ply.
NUM_STEPS = 90
NUM_UPDATES = 3000
KEEP_EVERY = 100
SGD_STEPS = 64
VALUE_SCALE = 4.0
#: The value head's init and attention key centring
#: (card_move_transformer.with_options).
VALUE_INIT = "torch_uniform"
CENTER_KEYS = True
UNIFORM_EVAL = "vs_uniform"
UNIFORM_EVERY, UNIFORM_DEALS, UNIFORM_SEED = 100, 512, 65535
SEED = 1

NOTES = (
    "scopone scientifico from scratch: one card move transformer on all four "
    "seats, ppo_magnet, pair reward; in-run evals are TRACKING tier"
)


def policy_kwargs(
    network: str = NETWORK,
    *,
    value_init: str = VALUE_INIT,
    center_keys: bool = CENTER_KEYS,
) -> dict[str, object]:
  """The network policy's arch_kwargs.

  Args:
    network: the catalog network.
    value_init: card_move_transformer.with_options's value_init.
    center_keys: card_move_transformer.with_options's center_keys.

  Returns:
    The arch_kwargs.
  """
  return common.network_policy_kwargs(
      scopone_scientifico.ScoponeScientificoEnv.name,
      planes.NAME,
      (planes.N_CHANNEL, planes.N_TOKEN),
      scopone_scientifico.NUM_ACTIONS,
      scopone_scientifico.NUM_PLAYERS,
      card_move_transformer.with_options(
          catalog.get(network), value_init=value_init, center_keys=center_keys
      ),
  )


def learner(num_updates: int = NUM_UPDATES):
  """The learner's PGConfig (module doc).

  Args:
    num_updates: the run length in updates.

  Returns:
    The pg.PGConfig.
  """
  return recipes.ppo_magnet_config(
      num_updates=num_updates,
      sgd_steps=SGD_STEPS,
      value_scale=VALUE_SCALE,
  )


def evals(
    every: int = UNIFORM_EVERY, deals: int = UNIFORM_DEALS
) -> tuple[runner.InLoopEval, ...]:
  """The in-run tracking evals.

  Args:
    every: updates between evals.
    deals: duplicate deals per eval.

  Returns:
    The evals.
  """
  return (
      runner.InLoopEval(
          UNIFORM_EVAL, every=every, deals=deals, seed=UNIFORM_SEED
      ),
  )


def build(
    name: str = NAME,
    *,
    num_updates: int = NUM_UPDATES,
    eval: object = None,  # pylint: disable=redefined-builtin
    notes: str = NOTES,
    metadata: object = None,
    value_init: str = VALUE_INIT,
    center_keys: bool = CENTER_KEYS,
) -> runner.LeagueRunConfig:
  """The run config (module doc).

  Args:
    name: the run name.
    num_updates: the run length in updates.
    eval: the in-run evals; None is evals().
    notes: the run notes.
    metadata: extra metadata (str values).
    value_init: policy_kwargs's value_init.
    center_keys: policy_kwargs's center_keys.

  Returns:
    The runner.LeagueRunConfig.
  """
  meta = dict(metadata or {})
  cfg = recipes.ppo_magnet_self_play(
      name,
      scopone_scientifico.ScoponeScientificoEnv.name,
      learner(num_updates),
      policy_kwargs(value_init=value_init, center_keys=center_keys),
      num_envs=NUM_ENVS,
      num_steps=NUM_STEPS,
      num_updates=num_updates,
      seed=SEED,
      keep_every=KEEP_EVERY,
      env_kwargs={},
      eval=evals() if eval is None else eval,
      notes=notes,
  )
  return dataclasses.replace(cfg, metadata={**dict(cfg.metadata), **meta})


def get_config() -> runner.LeagueRunConfig:
  """The run config (module doc).

  Returns:
    The runner.LeagueRunConfig.
  """
  return build()
