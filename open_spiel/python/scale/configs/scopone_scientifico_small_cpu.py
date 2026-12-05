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

r"""Scopone scientifico on a CPU: a small move transformer, a benchmark run.

The recipe of scopone_scientifico_move_transformer_self_play (one shared
card move transformer on all four seats, pure ppo_magnet self-play, pair
reward) shrunk to train on a laptop-class CPU in minutes, so the run can be
repeated as a benchmark: every seed is fixed, the network is float32 (bf16
matmuls are emulated, hence slow, on most CPUs) and the only score is the
duplicate eval against two uniform-random seats.

It reads the capture variant of the card planes
(encoders.scopone_scientifico_card_planes.CAPTURE_NAME: the card planes plus
each card's rank one-hot and whether playing it takes a card or clears the
table). On the plain card planes, where a rank is one scalar, this small
network stayed at the uniform player's level (about -0.2 to +0.5 points a
hand after 30-40 updates, at either step size); with the capture planes it
passes +8 within 10 updates.

  python -m open_spiel.python.scale.train \
      --config=scopone_scientifico_small_cpu \
      --checkpoint_dir=/tmp/scopone_small_cpu

Settings (the full recipe's in brackets):
  * network: card move transformer, depth DEPTH (2) [8], N_HEAD (4) [8]
    heads, D = 8 x N_HEAD x HEAD_OVER8 = 64 [384], FFN FF_FACTOR (2) x D [4],
    float32 [bf16]; value head torch_uniform and centred keys, as there;
    over the capture planes [51, 80] [the card planes, 39 x 80].
  * rollout: NUM_ENVS (128) [4,096] tables x NUM_STEPS (90) [90] plies, every
    seat a perspective seat (512 batch rows; about 11,500 decisions/update).
  * learner: ppo_magnet_config with SGD_STEPS (8) [64] minibatches of at most
    MINIBATCH (256) [4,096] plies (about 44 steps an update), forward chunks
    of FORWARD_CHUNK (256);
    a constant step size LR (1e-3) [clip(0.5 / (n + 1)**1.1, 5e-6, 1e-4)].
  * length: NUM_UPDATES (60) [3,000]; a keep every KEEP_EVERY (20).
  * eval: vs_uniform (the learner's pair, argmax, against two uniform-random
    seats) at update 0, every UNIFORM_EVERY (10) updates and at the end, on
    UNIFORM_DEALS (256) duplicate deal pairs from UNIFORM_SEED (65535): the
    deals are the same at every eval and in every run. The metric is
    eval/vs_uniform/mean, the learner pair's points minus random's per hand
    (-33..33).
  * seed: SEED (1).

Reference run (4 CPU cores, 15 GB, jax 0.12.0.1): 17 minutes in all, about
13 s an update (10 learning, 3.5 rollout) and 18 s an eval; peak memory well
under 2 GB. Two runs gave the same numbers update for update.
eval/vs_uniform/mean (se) by update:

  0: -2.03 (0.18)   10: +8.22 (0.24)   20: +8.05 (0.20)   30: +8.09 (0.20)
  40: +8.25 (0.21)  50: +7.29 (0.19)   60: +7.65 (0.19)

For scale, a hand-written greedy pair (take the most valuable capture, else
discard the least valuable card) scores +8.9 against the same opponents.

Every in-run number is TRACKING tier.
"""

import dataclasses

from open_spiel.python.scale.configs import recipes
from open_spiel.python.scale.core import schedules
from open_spiel.python.scale.encoders import (
    scopone_scientifico_card_planes as planes,
)
from open_spiel.python.scale.envs import scopone_scientifico
from open_spiel.python.scale.league import config_common as common
from open_spiel.python.scale.league import runner
from open_spiel.python.scale.networks import card_move_transformer

NAME = "scopone_scientifico_small_cpu"
DEPTH, N_HEAD, HEAD_OVER8, FF_FACTOR = 2, 4, 2, 2
COMPUTE_DTYPE = "float32"
NUM_ENVS = 128
NUM_STEPS = 90
NUM_UPDATES = 60
KEEP_EVERY = 20
SGD_STEPS = 8
MINIBATCH = 256
FORWARD_CHUNK = 256
#: A constant Adam step size: the recipe's clip(0.5 / (n + 1)**1.1, 5e-6,
#: 1e-4) sits at 1e-4 for the first ~2,300 updates, too slow for 60.
LR = 1e-3
VALUE_SCALE = 4.0
UNIFORM_EVAL = "vs_uniform"
UNIFORM_EVERY, UNIFORM_DEALS, UNIFORM_SEED = 10, 256, 65535
SEED = 1

NOTES = (
    "scopone scientifico CPU benchmark: a 2-layer d64 card move transformer "
    "on all four seats, ppo_magnet self-play, pair reward; TRACKING tier"
)


def network() -> dict[str, object]:
  """The small card move transformer's config (module doc)."""
  return card_move_transformer.card_move_transformer(
      depth=DEPTH,
      embed_dim_per_head_over8=HEAD_OVER8,
      n_head=N_HEAD,
      ff_factor=FF_FACTOR,
      in_channels=planes.N_CAPTURE_CHANNEL,
      n_card=scopone_scientifico.NUM_ACTIONS,
      n_special_action=0,
      compute_dtype=COMPUTE_DTYPE,
      value_init="torch_uniform",
      center_keys=True,
  )


def policy_kwargs() -> dict[str, object]:
  """The network policy's arch_kwargs."""
  return common.network_policy_kwargs(
      scopone_scientifico.ScoponeScientificoEnv.name,
      planes.CAPTURE_NAME,
      (planes.N_CAPTURE_CHANNEL, planes.N_TOKEN),
      scopone_scientifico.NUM_ACTIONS,
      scopone_scientifico.NUM_PLAYERS,
      network(),
  )


def learner(num_updates: int = NUM_UPDATES):
  """The learner's PGConfig (module doc).

  Args:
    num_updates: the run length in updates.

  Returns:
    The pg.PGConfig.
  """
  cfg = recipes.ppo_magnet_config(
      num_updates=num_updates,
      sgd_steps=SGD_STEPS,
      value_scale=VALUE_SCALE,
      minibatch_size=MINIBATCH,
      forward_chunk_rows=FORWARD_CHUNK,
  )
  return dataclasses.replace(
      cfg, lr=LR, lr_end=LR, lr_sched=schedules.constant(LR)
  )


def evals() -> tuple[runner.InLoopEval, ...]:
  """The in-run vs_uniform eval (module doc)."""
  return (
      runner.InLoopEval(
          UNIFORM_EVAL,
          every=UNIFORM_EVERY,
          deals=UNIFORM_DEALS,
          seed=UNIFORM_SEED,
      ),
  )


def get_config(num_updates: int = NUM_UPDATES) -> runner.LeagueRunConfig:
  """The run config (module doc).

  Args:
    num_updates: the run length in updates.

  Returns:
    The runner.LeagueRunConfig.
  """
  return recipes.ppo_magnet_self_play(
      NAME,
      scopone_scientifico.ScoponeScientificoEnv.name,
      learner(num_updates),
      policy_kwargs(),
      num_envs=NUM_ENVS,
      num_steps=NUM_STEPS,
      num_updates=num_updates,
      seed=SEED,
      keep_every=KEEP_EVERY,
      env_kwargs={},
      eval=evals(),
      notes=NOTES,
  )
