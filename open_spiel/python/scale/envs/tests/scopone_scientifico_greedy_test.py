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

"""envs.scopone_scientifico_greedy: the greedy player and its eval."""

import sys

import jax
import numpy as np
import pytest

from open_spiel.python.scale import deps

pytest.importorskip(deps.GAMES_PACKAGE)

# pylint: disable=g-import-not-at-top,wrong-import-position
from open_spiel.python.scale.core import types
from open_spiel.python.scale.envs import registry as env_registry
from open_spiel.python.scale.envs import scopone_scientifico as scopone
from open_spiel.python.scale.envs import scopone_scientifico_greedy as greedy
from open_spiel.python.scale.eval import match
from open_spiel.python.scale.eval import registry as eval_registry
from open_spiel.python.scale.league import runner
from open_spiel.python.scale.policies import uniform
# pylint: enable=g-import-not-at-top,wrong-import-position


def _info(table_cards, hand_cards):
  info = {k: np.asarray(v) for k, v in scopone.info_template().items()}
  table = np.zeros(40, bool)
  table[list(table_cards)] = True
  hand = np.zeros(40, bool)
  hand[list(hand_cards)] = True
  info.update(table=table, hand=hand, seat=np.int8(0), to_move=np.int8(0))
  info["pending"] = np.int8(-1)
  return info


def test_plays_the_best_capture_else_discards_the_cheapest():
  """A scopa beats a single take; with no take, the cheapest card goes."""
  # Table: asso and tre of suit 0. Hand: tre of suit 1 (takes the tre), quattro
  # of suit 1 (takes both: a scopa) and the settebello (no take).
  scores = np.asarray(greedy.action_scores(_info([0, 2], [12, 13, 26])))
  legal = np.zeros(80, bool)
  legal[[12, 13, 26]] = True
  assert int(np.argmax(np.where(legal, scores, -np.inf))) == 13
  # Table: a re (rank 10). Hand: the settebello and a due: no take; the due
  # is the cheaper discard.
  scores = np.asarray(greedy.action_scores(_info([9], [26, 1])))
  legal = np.zeros(80, bool)
  legal[[26, 1]] = True
  assert int(np.argmax(np.where(legal, scores, -np.inf))) == 1


def test_eval_is_registered_and_beats_uniform():
  """The game declares the eval; the greedy pair beats a uniform pair."""
  assert "scopone_scientifico.greedy" in runner.eval_names()
  env = env_registry.make("scopone_scientifico")
  ev = eval_registry.build(greedy.EVAL_NAME, env)
  u = match.Entrant(
      "uniform", uniform.UniformPolicy(env.name, 80, 4), {}, types.SAMPLE
  )
  res = ev.head_to_head(greedy.greedy_entrant(), u, n_deals=32,
                        key=jax.random.key(0))
  assert res.mean.mean > 4.0


if __name__ == "__main__":
  sys.exit(pytest.main([__file__, "-p", "no:cacheprovider", "-s"]))
