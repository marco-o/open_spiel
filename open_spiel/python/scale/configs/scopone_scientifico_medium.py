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

r"""Scopone scientifico, the middle size: between the CPU benchmark and the full run.

configs.scopone_scientifico_small_cpu scaled up (the full recipe,
scopone_scientifico_move_transformer_self_play, in brackets): a run sized for
a few hours on a CPU or well under an hour on one GPU, long enough to test
whether self-play gets past the hand-written greedy player.

  python -m open_spiel.python.scale.train \
      --config=scopone_scientifico_medium \
      --checkpoint_dir=/tmp/scopone_medium

Settings (small_cpu's in parentheses, the full recipe's in brackets):
  * network: card move transformer, depth DEPTH 4 (2) [8], N_HEAD 4 (4) [8]
    heads, D = 128 (64) [384], FFN FF_FACTOR 4 x D (2) [4], float32 (float32)
    [bf16], over the capture planes [51, 80] (as small_cpu) [card planes].
  * rollout: NUM_ENVS 256 (128) [4,096] tables x NUM_STEPS 90 plies (about
    22,500 decisions an update).
  * learner: ppo_magnet_config, minibatches of at most MINIBATCH 1,024 (256)
    [4,096] plies (about 22 steps an update), a constant step size LR 5e-4
    (1e-3) [clip(0.5 / (n + 1)**1.1, 5e-6, 1e-4)].
  * length: NUM_UPDATES 200 (60) [3,000]; a keep every KEEP_EVERY 50.
  * evals, every EVAL_EVERY 25 updates (and at 0 and the end), each on
    EVAL_DEALS 256 duplicate deal pairs from EVAL_SEED 65535 (the same deals
    every time and every run), the learner pair playing argmax:
      vs_uniform                   against two uniform-random seats;
      scopone_scientifico.greedy   against two greedy seats
                                   (envs.scopone_scientifico_greedy).
    Each is the learner pair's points minus the other pair's per hand.
  * seed: SEED 1.

Reference run (4 CPU cores, 15 GB, jax 0.12.0.1): 6 h 2 min in all, about
102 s an update (77 learning, 24 rollout) and 2 to 3 minutes for the two
evals; 512 tables took about 245 s an update. Points a hand (se about 0.2):

  update          0     25     50     75    100    125    150    175    200
  vs greedy    -9.05  +3.18  +3.47  +3.07  +4.04  +5.39  +4.96  +4.86  +4.96
  vs uniform   -0.85  +8.55  +7.89  +7.87  +8.24  +8.55  +8.49  +8.68  +8.50

The greedy pair itself scores +8.65 against uniform pairs, and
configs.scopone_scientifico_small_cpu's last checkpoint (update 60) +2.90
against greedy pairs.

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

NAME = "scopone_scientifico_medium"
DEPTH, N_HEAD, HEAD_OVER8, FF_FACTOR = 4, 4, 4, 4
COMPUTE_DTYPE = "float32"
NUM_ENVS = 256
NUM_STEPS = 90
NUM_UPDATES = 200
KEEP_EVERY = 50
SGD_STEPS = 8
MINIBATCH = 1024
FORWARD_CHUNK = 1024
LR = 5e-4
VALUE_SCALE = 4.0
EVALS = ("vs_uniform", "scopone_scientifico.greedy")
EVAL_EVERY, EVAL_DEALS, EVAL_SEED = 25, 256, 65535
SEED = 1

NOTES = (
    "scopone scientifico, middle size: a 4-layer d128 card move transformer "
    "on all four seats, ppo_magnet self-play, scored against uniform and "
    "greedy pairs; TRACKING tier"
)


def network() -> dict[str, object]:
  """The card move transformer's config (module doc)."""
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
  """The in-run evals (module doc)."""
  return tuple(
      runner.InLoopEval(name, every=EVAL_EVERY, deals=EVAL_DEALS, seed=EVAL_SEED)
      for name in EVALS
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
