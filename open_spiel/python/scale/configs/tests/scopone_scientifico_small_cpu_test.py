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

"""configs.scopone_scientifico_small_cpu: its settings stay the benchmark's."""

import sys

import pytest

from open_spiel.python.scale import deps

pytest.importorskip(deps.GAMES_PACKAGE)

# pylint: disable=g-import-not-at-top,wrong-import-position
from open_spiel.python.scale.configs import scopone_scientifico_small_cpu as sc
from open_spiel.python.scale.league import config_common as common
# pylint: enable=g-import-not-at-top,wrong-import-position


def test_config_shape():
  """The run's size, seed, network and eval are the documented ones."""
  cfg = common.load_config(sc.NAME)
  assert cfg.env == "scopone_scientifico"
  assert cfg.seed == sc.SEED == 1
  assert cfg.num_iterations == 60
  assert (cfg.league.num_envs, cfg.league.num_steps) == (128, 90)
  torso = sc.network()["torso"]
  assert (torso["depth"], torso["n_head"]) == (2, 4)
  assert 8 * torso["n_head"] * torso["embed_dim_per_head_over8"] == 64
  assert sc.network()["compute_dtype"] == "float32"
  (ev,) = cfg.eval
  assert (ev.name, ev.every, ev.deals, ev.seed) == ("vs_uniform", 10, 256, 65535)


if __name__ == "__main__":
  sys.exit(pytest.main([__file__, "-p", "no:cacheprovider", "-s"]))
