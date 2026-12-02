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

"""configs.scopone_scientifico_smoke: its shape, and a run on a CPU."""

import sys

import numpy as np
import pytest

from open_spiel.python.scale import deps

pytest.importorskip(deps.GAMES_PACKAGE)

# pylint: disable=g-import-not-at-top,wrong-import-position
from open_spiel.python.scale import train
from open_spiel.python.scale.configs import scopone_scientifico_smoke as ss
from open_spiel.python.scale.core import sides as sides_lib
from open_spiel.python.scale.league import config_common as common
# pylint: enable=g-import-not-at-top,wrong-import-position


def test_config_shape():
  """Config shape."""
  cfg = common.load_config("scopone_scientifico_smoke")
  assert cfg.env == "scopone_scientifico"
  assert cfg.league.self_play_seats == "one"
  assert cfg.league.payoff == "evaluator"
  env = common.build_env(cfg)
  assert sides_lib.sides_of(env) == sides_lib.Sides.partnerships(
      4, 2, constant_sum=True
  )


def test_league_runs_end_to_end_on_cpu(tmp_path):
  """The learner pair plays pool pairs; the league grows a pool."""
  cfg = ss.get_config()
  res = train.run(cfg, checkpoint_dir=str(tmp_path / "ckpt"))
  lg = res.league
  ls = lg.learners["main"]
  assert int(ls.updates) == ss.NUM_UPDATES
  live = [m for m in lg.members.values() if m.lifecycle != "evicted"]
  assert len(live) >= 2
  # The learner holds both seats of one pair, alternating by row.
  # pylint: disable-next=protected-access
  table, _, _, _ = lg._draw(ls, np.int64(0))
  persp = np.asarray(table.perspective_seat)
  b = lg.config.num_envs
  np.testing.assert_array_equal(persp, [[0, 2], [1, 3]] * (b // 2))
  slot = np.asarray(table.seat_slot)
  rows = np.arange(b)
  assert np.all(slot[rows, persp[:, 0]] == 0)
  assert np.all(slot[rows, persp[:, 1]] == 0)


if __name__ == "__main__":
  sys.exit(pytest.main([__file__, "-p", "no:cacheprovider", "-s"]))
