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

"""configs.scopone_scientifico_medium: its settings stay the documented ones."""

import sys

import pytest

from open_spiel.python.scale import deps

pytest.importorskip(deps.GAMES_PACKAGE)

# pylint: disable=g-import-not-at-top,wrong-import-position
from open_spiel.python.scale.configs import scopone_scientifico_medium as sm
from open_spiel.python.scale.encoders import (
    scopone_scientifico_card_planes as planes,
)
from open_spiel.python.scale.league import config_common as common
# pylint: enable=g-import-not-at-top,wrong-import-position


def test_config_shape():
  """The run's size, seed, network and evals are the documented ones."""
  cfg = common.load_config(sm.NAME)
  assert cfg.env == "scopone_scientifico"
  assert cfg.seed == 1
  assert cfg.num_iterations == 200
  assert (cfg.league.num_envs, cfg.league.num_steps) == (256, 90)
  net = sm.network()
  torso = net["torso"]
  assert (torso["depth"], torso["n_head"], torso["ff_factor"]) == (4, 4, 4)
  assert 8 * torso["n_head"] * torso["embed_dim_per_head_over8"] == 128
  assert torso["in_channels"] == planes.N_CAPTURE_CHANNEL
  assert net["compute_dtype"] == "float32"
  assert [(e.name, e.every, e.deals, e.seed) for e in cfg.eval] == [
      ("vs_uniform", 25, 256, 65535),
      ("scopone_scientifico.greedy", 25, 256, 65535),
  ]


if __name__ == "__main__":
  sys.exit(pytest.main([__file__, "-p", "no:cacheprovider", "-s"]))
