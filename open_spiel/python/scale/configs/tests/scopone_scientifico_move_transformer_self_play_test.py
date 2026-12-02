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

"""configs.scopone_scientifico_move_transformer_self_play: recipe, CPU run."""

import dataclasses
import sys

import jax
import numpy as np
import pytest

from open_spiel.python.scale import deps

pytest.importorskip(deps.GAMES_PACKAGE)

# pylint: disable=g-import-not-at-top,wrong-import-position
from open_spiel.python.scale import train
from open_spiel.python.scale.configs import (
    scopone_scientifico_move_transformer_self_play as smt,
)
from open_spiel.python.scale.core import arena as arena_lib
from open_spiel.python.scale.encoders import (
    scopone_scientifico_card_planes as planes,
)
from open_spiel.python.scale.league import config_common as common
from open_spiel.python.scale.league import runner
from open_spiel.python.scale.learners import pg
from open_spiel.python.scale.networks import card_move_transformer as cmt
from open_spiel.python.scale.networks import catalog
# pylint: enable=g-import-not-at-top,wrong-import-position


def test_recipe():
  cfg = common.load_config(smt.NAME)
  assert cfg == smt.get_config()
  assert cfg.env == "scopone_scientifico" and dict(cfg.env_kwargs) == {}
  assert cfg.league.self_play_seats == "all"
  assert cfg.league.num_envs == 4096 and cfg.league.num_steps == 90
  assert cfg.run_updates() == 3000 and cfg.keep_every == 100
  lc = cfg.learner.learner
  assert lc.loss == "ppo_magnet" and lc.credit == "seat"
  assert lc.loss_config.field_players == 0  # the env's returns are the pair's
  assert lc.value_scale == 4.0 and lc.gamma == 1.0
  assert lc.sgd_steps == 64 and lc.value_rows == ""
  net = cfg.policy_kwargs["network"]
  assert net["torso"]["kind"] == "card_move_transformer"
  assert (
      net["value_head"]["init_scheme"] == "torch_uniform"
      and net["torso"]["center_keys"]
  )
  assert net["torso"]["in_channels"] == planes.N_CHANNEL == 39
  assert net["torso"]["n_card"] == 80
  assert net["torso"]["n_special_action"] == 0
  assert (
      cfg.policy_kwargs["num_players"] == 4
      and cfg.policy_kwargs["num_actions"] == 80
  )


def _small(cfg, num_updates=2):
  """The config at CPU size: a small network, 8 x 48 plies, small batches.

  Args:
    cfg: the run config.
    num_updates: the run length.

  Returns:
    The small config.
  """
  cfg = common.with_overrides(
      cfg, num_updates=num_updates, num_envs=8, num_steps=48
  )
  net = cmt.card_move_transformer(
      depth=1,
      embed_dim_per_head_over8=1,
      n_head=2,
      ff_factor=2,
      in_channels=planes.N_CHANNEL,
      n_card=planes.N_TOKEN,
      n_special_action=0,
      compute_dtype="float32",
  )
  lc = dataclasses.replace(
      cfg.learner.learner, minibatch_size=64, sgd_steps=3, forward_chunk_rows=64
  )
  return dataclasses.replace(
      cfg,
      policy_kwargs={**dict(cfg.policy_kwargs), "network": net},
      learner=dataclasses.replace(cfg.learner, learner=lc),
      eval=smt.evals(every=1, deals=4),
      keep_every=1,
  )


def test_rollout_rewards_are_pair_points():
  """Partners share a reward, opponents get its negative."""
  cfg = _small(smt.get_config())
  parts = runner.one_slot_parts(cfg)
  learner = pg.PGLearner(parts.policy, cfg.learner.learner)
  s0 = learner.init(jax.random.key(0), parts.env)
  params = parts.slot_params(s0.params)
  n_envs, n_steps = 8, 120
  dk, pk = arena_lib.independent_keys(jax.random.key(3), n_envs, 4)
  state = parts.arena.reset(params, parts.table, dk, pk)
  _, batch, log = parts.arena.rollout(params, parts.table, state, n_steps)
  rewards = np.asarray(log.rewards, np.float32)  # [E, T, 4]
  np.testing.assert_array_equal(rewards[..., 0], rewards[..., 2])
  np.testing.assert_array_equal(rewards[..., 1], rewards[..., 3])
  np.testing.assert_array_equal(rewards[..., 0], -rewards[..., 1])
  assert np.abs(rewards).sum() > 0
  acted = np.asarray(batch.valid)
  # One seat of four acts at each ply.
  assert 0.2 < acted.mean() < 0.3, acted.mean()


def test_runs_end_to_end_on_cpu(tmp_path):
  cfg = _small(smt.get_config())
  res = train.run(cfg, checkpoint_dir=str(tmp_path / "ckpt"))
  ls = res.league.learners["main"]
  assert int(ls.updates) == 2
  table, _, _, _ = res.league._draw(ls, np.int64(0))  # pylint: disable=protected-access
  assert np.asarray(table.seat_slot).shape == (8, 4)
  assert (np.asarray(table.seat_slot) == 0).all()


def test_network_options():
  """The defaults add the value-head init and key centring to the network."""
  base = catalog.get(smt.NETWORK)
  assert (
      smt.policy_kwargs(value_init="lecun", center_keys=False)["network"]
      == base
  )
  net = smt.policy_kwargs()["network"]
  assert {k: v for k, v in net["torso"].items() if k != "center_keys"} == base[
      "torso"
  ]
  with pytest.raises(ValueError, match="value_init"):
    smt.policy_kwargs(value_init="orthogonal")


if __name__ == "__main__":
  sys.exit(pytest.main([__file__, "-p", "no:cacheprovider", "-s"]))
