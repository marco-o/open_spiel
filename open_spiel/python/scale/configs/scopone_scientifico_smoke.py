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

r"""A scopone scientifico league smoke: one learner pair against a pool.

Scopone scientifico (envs.scopone_scientifico) is a partnership game: seats
{0, 2} against {1, 3}, zero-sum. The learner holds one pair (both seats;
the pair alternates by row) and the other pair draws one member from the
learner's opponent mixture per row, which plays both of its seats. The pool
is lagged snapshots harvested every SNAPSHOT_EVERY updates (newest
MAX_POOL), POOL_SLOTS of them seated per round, a quarter of the rows on the
latest snapshot. Returns are the pair difference, -33..33. A tiny MLP over
OpenSpiel's information-state tensor and a few deals: a smoke of the wiring,
not a training run (tracking tier; its numbers are not findings).

  python -m open_spiel.python.scale.train --config=scopone_scientifico_smoke \
      --checkpoint_dir=/tmp/scopone
"""

import dataclasses
from typing import Any

from open_spiel.python.scale.core import schedules
from open_spiel.python.scale.encoders import scopone_scientifico as enc
from open_spiel.python.scale.envs import scopone_scientifico
from open_spiel.python.scale.league import config_common as common
from open_spiel.python.scale.league import kinds
from open_spiel.python.scale.league import runner
from open_spiel.python.scale.learners import losses
from open_spiel.python.scale.learners import pg
from open_spiel.python.scale.networks import catalog

NAME = "scopone_scientifico_smoke"
NUM_UPDATES = 6
NUM_ENVS = 16
NUM_STEPS = 48  # a hand is about 43 decisions
SNAPSHOT_EVERY = 2
MAX_POOL = 3
POOL_SLOTS = 2
SELF_WEIGHT = 0.25
EVAL_DEALS = 4
WIDTHS = (32,)
VALUE_SCALE = 4.0


def policy_kwargs(widths=WIDTHS) -> dict[str, Any]:
  """A separate-torso MLP over OpenSpiel's information-state tensor.

  Args:
    widths: the hidden widths.

  Returns:
    The network's arch_kwargs.
  """
  return common.network_policy_kwargs(
      scopone_scientifico.ScoponeScientificoEnv.name,
      enc.INFO_STATE.name,
      enc.INFO_STATE.shape,
      scopone_scientifico.NUM_ACTIONS,
      scopone_scientifico.NUM_PLAYERS,
      catalog.mlp(list(widths), "relu", "separate"),
  )


def learner(num_updates: int = NUM_UPDATES) -> kinds.PG:
  """The PPO learner of the smoke.

  Args:
    num_updates: the run length in updates.

  Returns:
    The kinds.PG spec.
  """
  return kinds.PG(
      pg.PGConfig(
          loss="ppo",
          lr=2.5e-4,
          lr_end=2.5e-4,
          anneal_lr=False,
          num_updates=int(num_updates),
          max_grad_norm=0.5,
          adam_eps=1e-5,
          use_adamw=False,
          update_epochs=1,
          num_minibatches=2,
          shuffle="flat",
          gamma=1.0,
          gae_lambda=0.95,
          pg=losses.PGLossConfig(clip_eps=0.2, vf_coef=0.5, clip_value=False),
          ent_coef=schedules.constant(0.01),
          kl_coef=schedules.constant(0.0),
          value_scale=VALUE_SCALE,
      )
  )


def get_config(
    num_updates: int = NUM_UPDATES, num_envs: int = NUM_ENVS
) -> runner.LeagueRunConfig:
  """The smoke's run config (module doc).

  Args:
    num_updates: the run length in updates.
    num_envs: Arena rows per update.

  Returns:
    The LeagueRunConfig.
  """
  cfg = runner.snapshot_pool(
      NAME,
      scopone_scientifico.ScoponeScientificoEnv.name,
      learner(num_updates),
      policy_kwargs(),
      num_envs=int(num_envs),
      num_steps=NUM_STEPS,
      num_updates=int(num_updates),
      snapshot_every=SNAPSHOT_EVERY,
      harvest_every=SNAPSHOT_EVERY,
      max_pool=MAX_POOL,
      self_weight=SELF_WEIGHT,
      pool_slots=POOL_SLOTS,
      keep_every=int(num_updates),
      notes=(
          "scopone scientifico league smoke: 2 pairs, learner pair v pool "
          "pair; tracking tier"
      ),
  )
  league = dataclasses.replace(
      cfg.league, payoff="evaluator", eval_deals=EVAL_DEALS, eval_max_rows=64
  )
  return dataclasses.replace(cfg, league=league)
