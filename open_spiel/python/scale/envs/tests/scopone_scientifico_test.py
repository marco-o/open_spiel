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

"""envs.scopone_scientifico.

The Env contract with privacy, sides and identity, and equality with
OpenSpiel's scopone_scientifico on random games: every chance distribution,
actor, legal-action set, both tensors (all four seats) and return equal, the
deal replayed from pyspiel's chance outcomes. Released OpenSpiel has no
scopone_scientifico, so the comparison skips unless the installed pyspiel
has the game. SCOPONE_PYSPIEL_GAMES sets the games (default 30).
"""

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from open_spiel.python.scale.core import sides as sides_lib
from open_spiel.python.scale.envs import registry
from open_spiel.python.scale.envs import scopone_scientifico as scopone
from open_spiel.python.scale.testing import check_env

pyspiel = pytest.importorskip("pyspiel")

#: Random games of the pyspiel comparison.
PYSPIEL_GAMES = int(os.environ.get("SCOPONE_PYSPIEL_GAMES", "30"))


@pytest.fixture(name="env", scope="module")
def _env_fixture():
  """The scopone env.

  Returns:
    The ScoponeScientificoEnv.
  """
  return scopone.ScoponeScientificoEnv()


def _play(env, seed, plies):
  """A state `plies` random decisions into the hand of deal `seed`."""
  step = _jitted(env)
  s = env.init(jax.random.key(seed))
  rng = np.random.default_rng(seed)
  for t in range(plies):
    if bool(env.terminal(s)):
      break
    legal = np.flatnonzero(np.asarray(env.legal_mask(s)))
    s = step(s, int(rng.choice(legal)), jax.random.key(1000 + t))
  return s


_STEPS = {}


def _jitted(env):
  """env.step, jitted once per env."""
  if id(env) not in _STEPS:
    _STEPS[id(env)] = jax.jit(env.step)
  return _STEPS[id(env)]


def test_check_env_passes_with_privacy(env):
  """Check env passes with privacy."""
  check_env.check_env(env, hide_fn=scopone.hide_hidden_cards, num_playouts=32)


def test_sides_are_two_zero_sum_pairs(env):
  """Sides are {0, 2} and {1, 3}, zero-sum."""
  assert sides_lib.sides_of(env) == sides_lib.Sides.partnerships(
      4, 2, constant_sum=True
  )
  assert env.zero_sum
  assert sides_lib.sides_of(env).seats(0) == (0, 2)


def test_registry_spec_and_identity(env):
  """Registry spec and rules identity."""
  assert registry.spec("scopone_scientifico").kwargs == {}
  assert registry.spec_of(env) == registry.spec("scopone_scientifico")
  made = registry.make("scopone_scientifico")
  assert isinstance(made, scopone.ScoponeScientificoEnv)
  assert registry.rules_sha(made) == scopone.rules_sha()
  with pytest.raises(TypeError):
    scopone.ScoponeScientificoEnv(target=11)


def test_info_state_matches_template(env):
  """Info state matches template."""
  s = _play(env, 0, 10)
  info = env.info_state(s, 1)
  tmpl = scopone.info_template()
  assert set(info) == set(tmpl)
  for k, v in tmpl.items():
    assert info[k].shape == v.shape and info[k].dtype == v.dtype, k


def test_info_state_public_fields_follow_from_the_plays(env):
  """Table, piles and scope are what the plays in the InfoState give."""
  for seed in range(4):
    s = _play(env, seed, 37)
    info = jax.tree.map(np.asarray, env.info_state(s, 2))
    n = int(info["n_plays"])
    played = set()
    left = set()  # cards whose play took nothing
    taken = set()
    for k in range(n):
      card = int(info["play_card"][k])
      took = set(np.flatnonzero(info["play_taken"][k]).tolist())
      played.add(card)
      if not took:
        left.add(card)
      taken |= took
    on_table = left - taken
    assert set(np.flatnonzero(info["table"]).tolist()) == on_table
    in_piles = set(np.flatnonzero(info["pile"] >= 0).tolist())
    assert in_piles == played - on_table
    assert (info["play_card"][n:] == -1).all()
    assert int(info["to_move"]) == int(env.actor(s))


def test_hide_hidden_cards_moves_only_unseen_cards(env):
  """Hide hidden cards keeps every seat's count and the viewer's hand."""
  s = _play(env, 3, 9)
  h = scopone.hide_hidden_cards(env, s, 0, jax.random.key(7))
  for q in range(-1, 4):
    assert (np.asarray(h.owner) == q).sum() == (np.asarray(s.owner) == q).sum()
  np.testing.assert_array_equal(
      np.asarray(h.owner) == 0, np.asarray(s.owner) == 0
  )
  played = np.asarray(s.played)
  np.testing.assert_array_equal(
      np.asarray(h.owner)[played], np.asarray(s.owner)[played]
  )
  assert not np.array_equal(np.asarray(h.owner), np.asarray(s.owner))


def test_labels_are_the_deal(env):
  """Labels carry the deal."""
  s = _play(env, 1, 5)
  labels = env.labels(s, 0)
  np.testing.assert_array_equal(
      np.asarray(labels["deal_owner"]), np.asarray(s.owner)
  )
  for q in range(4):
    assert (np.asarray(labels["deal_owner"]) == q).sum() == 10


def _lockstep(env, games, seed):
  """Plays random games of the env and pyspiel in lockstep and compares.

  Args:
    env: The ScoponeScientificoEnv.
    games: The games.
    seed: The seed.

  Returns:
    (decision nodes compared, chance nodes compared, capture choices seen).
  """
  os_game = pyspiel.load_game("scopone_scientifico")
  game = env.game
  info = jax.jit(jax.vmap(game.information_state_tensor, in_axes=(None, 0)))
  obs = jax.jit(jax.vmap(game.observation_tensor, in_axes=(None, 0)))
  apply = jax.jit(env.apply)
  apply_chance = jax.jit(env.apply_chance)
  legal = jax.jit(env.legal_mask)
  actor = jax.jit(env.actor)
  is_chance = jax.jit(env.is_chance)
  probs = jax.jit(env.chance_probs)
  rets = jax.jit(env.returns)
  seats = jnp.arange(4)
  rng = np.random.default_rng(seed)
  nodes = chance_nodes = choices = 0
  for g in range(games):
    os_s, s = os_game.new_initial_state(), env.root()
    while not os_s.is_terminal():
      ctx = f"game {g} history {os_s.history()}"
      assert not bool(env.terminal(s)), ctx
      if os_s.is_chance_node():
        assert bool(is_chance(s)), ctx
        outs, ps = zip(*os_s.chance_outcomes())
        p = np.asarray(probs(s))
        assert set(np.flatnonzero(p).tolist()) == set(outs), ctx
        np.testing.assert_allclose(p[list(outs)], ps, rtol=1e-6, err_msg=ctx)
        a = int(rng.choice(outs, p=ps))
        os_s.apply_action(a)
        s = apply_chance(s, a)
        chance_nodes += 1
        continue
      assert not bool(is_chance(s)), ctx
      assert int(actor(s)) == os_s.current_player(), ctx
      mask = np.asarray(legal(s))
      assert np.flatnonzero(mask).tolist() == sorted(os_s.legal_actions()), ctx
      choices += int(mask[scopone.NUM_CARDS:].any())
      x, o = np.asarray(info(s, seats)), np.asarray(obs(s, seats))
      for q in range(4):
        np.testing.assert_array_equal(
            x[q], np.asarray(os_s.information_state_tensor(q)),
            err_msg=f"{ctx} seat {q}",
        )
        np.testing.assert_array_equal(
            o[q], np.asarray(os_s.observation_tensor(q)),
            err_msg=f"{ctx} seat {q}",
        )
      np.testing.assert_array_equal(
          np.asarray(rets(s)), os_s.returns(), err_msg=ctx
      )
      nodes += 1
      a = int(rng.choice(os_s.legal_actions()))
      os_s.apply_action(a)
      s = apply(s, a)
    assert bool(env.terminal(s)) and int(actor(s)) == -1
    np.testing.assert_array_equal(
        np.asarray(rets(s)), os_s.returns(), err_msg=f"game {g} returns"
    )
  return nodes, chance_nodes, choices


def test_matches_pyspiel_on_random_games(env):
  """Matches OpenSpiel's scopone_scientifico on random games."""
  if "scopone_scientifico" not in pyspiel.registered_names():
    pytest.skip("the installed pyspiel has no scopone_scientifico")
  nodes, chance_nodes, choices = _lockstep(env, PYSPIEL_GAMES, seed=11)
  assert chance_nodes == 40 * PYSPIEL_GAMES
  assert nodes >= 40 * PYSPIEL_GAMES
  print(
      f"scopone vs pyspiel: {PYSPIEL_GAMES} games, {nodes} decision nodes "
      f"({choices} capture choices) and {chance_nodes} chance nodes equal"
  )


if __name__ == "__main__":
  sys.exit(
      pytest.main(
          [__file__, "--import-mode=importlib", "-p", "no:cacheprovider", "-s"]
      )
  )
