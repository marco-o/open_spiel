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

"""Tests of the scopone_scientifico encoders.

encoders.scopone_scientifico: the info-state and observation encoders equal
the JAX game's own tensors on every seat of random hands (the JAX game is
checked against OpenSpiel's elsewhere), and pyspiel's when it has the game.
encoders.scopone_scientifico_card_planes: shape, privacy, token layout and
a few planes by hand.
"""

import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from open_spiel.python.scale import deps

pytest.importorskip(deps.GAMES_PACKAGE)

# pylint: disable=g-import-not-at-top,wrong-import-position
from open_spiel.python.scale.encoders import registry
from open_spiel.python.scale.encoders import scopone_scientifico as enc
from open_spiel.python.scale.envs import scopone_scientifico as scopone

planes_lib = pytest.importorskip(
    "open_spiel.python.scale.encoders.scopone_scientifico_card_planes"
)
# pylint: enable=g-import-not-at-top,wrong-import-position


@pytest.fixture(name="env", scope="module")
def _env_fixture():
  return scopone.ScoponeScientificoEnv()


def _hands(env, games, seed):
  """Every decision state of `games` random hands."""
  step = jax.jit(env.step)
  out = []
  for g in range(games):
    s = env.init(jax.random.key(seed + g))
    rng = np.random.default_rng(seed + g)
    t = 0
    while not bool(env.terminal(s)):
      out.append(s)
      legal = np.flatnonzero(np.asarray(env.legal_mask(s)))
      s = step(s, int(rng.choice(legal)), jax.random.key(10_000 + 97 * g + t))
      t += 1
  return out


def test_registered(env):
  """Names, games, shapes and the lazy card planes."""
  info = registry.get(enc.INFO_STATE_NAME)
  assert info.shape == (3364,) and info.game == env.name
  obs = registry.get(enc.OBSERVATION_NAME)
  assert obs.shape == (450,) and obs.game == env.name
  planes = registry.get(planes_lib.NAME)
  assert planes.shape == (planes_lib.N_CHANNEL, 80)
  assert planes_lib.NAME in registry.LAZY


def test_encoders_equal_the_games_tensors(env):
  """Both encoders equal the game's own tensors on every seat."""
  info_enc = jax.jit(lambda s, q: enc.info_state(env.info_state(s, q)))
  obs_enc = jax.jit(lambda s, q: enc.observation(env.info_state(s, q)))
  info_own = jax.jit(env.game.information_state_tensor)
  obs_own = jax.jit(env.game.observation_tensor)
  states = _hands(env, 4, seed=0)
  assert len(states) >= 160
  for s in states:
    for q in range(4):
      np.testing.assert_array_equal(
          np.asarray(info_enc(s, q)), np.asarray(info_own(s, q))
      )
      np.testing.assert_array_equal(
          np.asarray(obs_enc(s, q)), np.asarray(obs_own(s, q))
      )


def test_encoders_equal_pyspiel(env):
  """Both encoders equal pyspiel's tensors along random histories."""
  pyspiel = pytest.importorskip("pyspiel")
  if "scopone_scientifico" not in pyspiel.registered_names():
    pytest.skip("the installed pyspiel has no scopone_scientifico")
  os_game = pyspiel.load_game("scopone_scientifico")
  apply = jax.jit(env.apply)
  info_enc = jax.jit(lambda s, q: enc.info_state(env.info_state(s, q)))
  obs_enc = jax.jit(lambda s, q: enc.observation(env.info_state(s, q)))
  rng = np.random.default_rng(3)
  for _ in range(3):
    os_s, s = os_game.new_initial_state(), env.root()
    while not os_s.is_terminal():
      if not os_s.is_chance_node():
        for q in range(4):
          np.testing.assert_array_equal(
              np.asarray(info_enc(s, q)),
              np.asarray(os_s.information_state_tensor(q)),
          )
          np.testing.assert_array_equal(
              np.asarray(obs_enc(s, q)),
              np.asarray(os_s.observation_tensor(q)),
          )
      a = int(rng.choice(os_s.legal_actions()))
      os_s.apply_action(a)
      s = apply(s, a)


def test_card_planes_finite_and_privacy(env):
  """Hidden hands never change a seat's planes."""
  planes = jax.jit(lambda s, q: planes_lib.card_planes(env.info_state(s, q)))
  states = _hands(env, 2, seed=20)
  for i, s in enumerate(states[::7]):
    for q in range(4):
      x = np.asarray(planes(s, q))
      assert x.shape == (planes_lib.N_CHANNEL, 80) and np.isfinite(x).all()
      hidden = scopone.hide_hidden_cards(env, s, q, jax.random.key(i))
      np.testing.assert_array_equal(x, np.asarray(planes(hidden, q)))


def test_card_planes_by_hand(env):
  """Token layout, the hand, the table and the actor."""
  ch = {name: k for k, name in enumerate(planes_lib.CHANNELS)}
  s = _hands(env, 1, seed=5)[9]  # nine plays in: seat 1 to move
  seat = int(env.actor(s))
  info = jax.tree.map(np.asarray, env.info_state(s, seat))
  x = np.asarray(planes_lib.card_planes(env.info_state(s, seat)))
  # Both columns of a card carry the same card planes.
  np.testing.assert_array_equal(
      x[ch["my_hand"], :40], x[ch["my_hand"], 40:]
  )
  np.testing.assert_array_equal(x[ch["my_hand"], :40], info["hand"])
  np.testing.assert_array_equal(x[ch["on_table"], :40], info["table"])
  np.testing.assert_array_equal(x[ch["token_play"]], np.arange(80) < 40)
  np.testing.assert_array_equal(x[ch["token_take"]], np.arange(80) >= 40)
  assert (x[ch["b_actor_rel0"]] == 1).all()
  assert (x[ch["b_actor_rel1"]] == 0).all()
  # The settebello (7 di Denari, card 26) is marked once per kind.
  assert np.flatnonzero(x[ch["settebello"]]).tolist() == [26, 66]
  # Every card is in exactly one of: my hand, played by someone, unseen.
  played = x[ch["played_by_rel0"] : ch["played_by_rel3"] + 1, :40].sum(0)
  np.testing.assert_array_equal(
      x[ch["my_hand"], :40] + played + x[ch["unseen"], :40],
      np.ones(40),
  )


def test_capture_planes(env):
  """The capture variant: the card planes, then rank, captures and sweeps."""
  cap = jax.jit(lambda s, q: planes_lib.capture_planes(env.info_state(s, q)))
  base = planes_lib.N_CHANNEL
  for i, s in enumerate(_hands(env, 2, seed=21)[::5]):
    q = int(env.actor(s)) if int(env.actor(s)) >= 0 else 0
    x = np.asarray(cap(s, q))
    assert x.shape == (planes_lib.N_CAPTURE_CHANNEL, 80)
    np.testing.assert_allclose(
        x[:base],
        np.asarray(planes_lib.card_planes(env.info_state(s, q))),
        atol=1e-6,
    )
    np.testing.assert_array_equal(x[base:, :40], x[base:, 40:])
    rank = np.arange(40) % 10
    np.testing.assert_array_equal(x[base : base + 10, :40].argmax(0), rank)
    hidden = scopone.hide_hidden_cards(env, s, q, jax.random.key(i))
    np.testing.assert_array_equal(x, np.asarray(cap(hidden, q)))
  # By hand: an asso (card 0) and a tre (card 12) on the table.
  info = {k: np.asarray(v) for k, v in scopone.info_template().items()}
  table = np.zeros(40, bool)
  table[[0, 12]] = True
  info.update(table=table, seat=np.int8(0), to_move=np.int8(0))
  info["pending"] = np.int8(-1)
  x = np.asarray(planes_lib.capture_planes(info))
  # Ranks 1 and 3 take their match, 4 takes both (a scopa); the rest none.
  assert np.flatnonzero(x[base + 10, :10]).tolist() == [0, 2, 3]
  assert np.flatnonzero(x[base + 11, :10]).tolist() == [3]


if __name__ == "__main__":
  sys.exit(
      pytest.main(
          [__file__, "--import-mode=importlib", "-p", "no:cacheprovider"]
      )
  )
