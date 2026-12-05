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

"""Scopone scientifico card planes over its InfoState: f32[N_CHANNEL, 80].

Importing this module registers the encoder; encoders.registry.LAZY names
this module, so a lookup of the name imports it (no import by the caller).

One column per action, so a card move transformer reads one token per
action and points at it (networks.card_move_transformer with 80 card tokens
and no special actions): columns 0..39 play card c from the hand, columns
40..79 take table card c while a capture is chosen (card = suit * 10 + rank
- 1). Both columns of a card carry the same card planes; the token planes
say which kind of action the column is. One row per channel (CHANNELS),
from one seat's view; seats are relative to the viewer (rel 0 the viewer, 1
the next to play, 2 the partner, 3 the one before). Only what the seat may
know is encoded: its hand and deal, the table, both piles, who played each
card, the capture being chosen, and the cards no one has shown (`unseen`:
in another hand).

  card planes: my_hand, my_dealt, on_table, pile_own, pile_other,
    played_by_rel0..3, pending, chosen, last_played, last_taken, unseen,
    suit0..3, rank_over10, primiera_over7, settebello, token_play,
    token_take.
  broadcast planes (one value over every column): actor_rel0..3,
    phase_capture, terminal, scope_own_over10, scope_other_over10,
    last_taker_own, last_taker_other, n_plays_over40, table_over10,
    cards_own_over40, cards_other_over40, denari_own_over10,
    denari_other_over10.
"""

import jax
import jax.numpy as jnp

from open_spiel.python.jax.games import scopone_scientifico as game
from open_spiel.python.scale.encoders import registry
from open_spiel.python.scale.envs import scopone_scientifico

F32 = jnp.float32
I32 = jnp.int32
NAME = "scopone_scientifico_card_planes"
N_CARD = game.NUM_CARDS
N_PLAYER = game.NUM_PLAYERS
N_SUIT = game.NUM_SUITS
N_RANK = game.NUM_RANKS
#: One token per action: 40 plays, then 40 takes.
N_TOKEN = game.NUM_DISTINCT_ACTIONS

CARD_PLANES = (
    ("my_hand", "my_dealt", "on_table", "pile_own", "pile_other")
    + tuple(f"played_by_rel{k}" for k in range(N_PLAYER))
    + ("pending", "chosen", "last_played", "last_taken", "unseen")
    + tuple(f"suit{s}" for s in range(N_SUIT))
    + ("rank_over10", "primiera_over7", "settebello")
    + ("token_play", "token_take")
)
BROADCAST_PLANES = (
    tuple(f"b_actor_rel{k}" for k in range(N_PLAYER))
    + ("b_phase_capture", "b_terminal")
    + ("b_scope_own_over10", "b_scope_other_over10")
    + ("b_last_taker_own", "b_last_taker_other")
    + ("b_n_plays_over40", "b_table_over10")
    + ("b_cards_own_over40", "b_cards_other_over40")
    + ("b_denari_own_over10", "b_denari_other_over10")
)
CHANNELS = CARD_PLANES + BROADCAST_PLANES
N_CHANNEL = len(CHANNELS)
assert len(set(CHANNELS)) == N_CHANNEL

# Primiera value of each rank in points (Asso 5.5, pictures 0).
_PRIMIERA = (5.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.0, 0.0, 0.0)


def _played_by(info):
  """bool[4, 40]: the cards each seat (relative to the viewer) has played."""
  seat = info["seat"].astype(I32)
  n = info["n_plays"].astype(I32)
  k = jnp.arange(N_CARD)
  rel = (k % N_PLAYER - seat) % N_PLAYER
  card = jnp.where(k < n, info["play_card"].astype(I32), N_CARD)
  played = jnp.zeros((N_PLAYER, N_CARD), jnp.bool_)
  played = played.at[rel, card].set(True, mode="drop")
  pending = info["pending"].astype(I32)
  pending_rel = (info["to_move"].astype(I32) - seat) % N_PLAYER
  return played.at[pending_rel, jnp.where(pending >= 0, pending, N_CARD)].set(
      True, mode="drop"
  )


def card_planes(info) -> jax.Array:
  """The card planes of one seat's InfoState (module doc).

  Args:
    info: one seat's InfoState (envs.scopone_scientifico).

  Returns:
    f32[N_CHANNEL, 80].
  """
  seat = info["seat"].astype(I32)
  team = seat % game.NUM_TEAMS
  ids = jnp.arange(N_CARD)
  suit = ids // N_RANK
  rank = ids % N_RANK + 1
  pile = info["pile"].astype(I32)
  n = info["n_plays"].astype(I32)
  last = jnp.maximum(n - 1, 0)
  has_last = n > 0
  last_card = info["play_card"].astype(I32)[last]
  played_by = _played_by(info)
  played = played_by.any(axis=0)
  hand = info["hand"]
  pending = info["pending"].astype(I32)
  to_move = info["to_move"].astype(I32)
  terminal = (to_move < 0) & (n >= N_CARD)

  card = jnp.stack(
      [
          hand,
          info["dealt"],
          info["table"],
          pile == team,
          pile == 1 - team,
      ]
      + [played_by[k] for k in range(N_PLAYER)]
      + [
          ids == pending,
          info["chosen"],
          has_last & (ids == last_card),
          has_last & info["play_taken"][last],
          ~hand & ~played,
      ]
      + [suit == s for s in range(N_SUIT)]
  ).astype(F32)
  values = jnp.stack([
      rank.astype(F32) / 10.0,
      jnp.asarray(_PRIMIERA, F32)[rank - 1] / 7.0,
      (ids == game.DENARI * N_RANK + 6).astype(F32),
  ])
  card = jnp.concatenate([card, values])
  # Both columns of a card carry its planes; the token planes tell them apart.
  card = jnp.concatenate([card, card], axis=1)
  token = jnp.arange(N_TOKEN) >= N_CARD
  card = jnp.concatenate(
      [card, jnp.stack([~token, token]).astype(F32)]
  )

  scope = info["scope"].astype(F32)
  last_taker = info["last_taker"].astype(I32)
  mine = pile == team
  theirs = pile == 1 - team
  denari = suit == game.DENARI
  actor = (to_move >= 0) & (
      jnp.arange(N_PLAYER) == (to_move - seat) % N_PLAYER
  )
  broadcast = jnp.concatenate([
      actor.astype(F32),
      jnp.stack([
          (pending >= 0).astype(F32),
          terminal.astype(F32),
          scope[team] / 10.0,
          scope[1 - team] / 10.0,
          (last_taker == team).astype(F32),
          ((last_taker >= 0) & (last_taker != team)).astype(F32),
          n.astype(F32) / N_CARD,
          info["table"].sum().astype(F32) / 10.0,
          mine.sum().astype(F32) / N_CARD,
          theirs.sum().astype(F32) / N_CARD,
          (mine & denari).sum().astype(F32) / 10.0,
          (theirs & denari).sum().astype(F32) / 10.0,
      ]),
  ])
  broadcast = jnp.broadcast_to(broadcast[:, None], (len(BROADCAST_PLANES), N_TOKEN))
  out = jnp.concatenate([card, broadcast])
  assert out.shape == (N_CHANNEL, N_TOKEN)
  return out


CARD_PLANES_ENCODER = registry.register(
    registry.Encoder(
        name=NAME,
        game=scopone_scientifico.ScoponeScientificoEnv.name,
        shape=(N_CHANNEL, N_TOKEN),
        dtype=F32,
        fn=card_planes,
        reference="",
    )
)


#: The capture-feature variant (configs.scopone_scientifico_small_cpu): the
#: card planes above plus, per card (both columns), its rank one-hot and two
#: facts of playing it now onto the table: whether it takes any card and
#: whether some capture of it clears the table (a scopa). Both follow from the
#: table and the card alone, so the variant encodes nothing the seat may not
#: know; they spare a small network learning rank equality and capture sums.
CAPTURE_NAME = "scopone_scientifico_card_planes_capture"
CAPTURE_PLANES = tuple(f"rank{r}" for r in range(1, N_RANK + 1)) + (
    "captures",
    "sweeps",
)
N_CAPTURE_CHANNEL = N_CHANNEL + len(CAPTURE_PLANES)


def capture_planes(info) -> jax.Array:
  """card_planes plus CAPTURE_PLANES: f32[N_CAPTURE_CHANNEL, 80].

  Args:
    info: one seat's InfoState (envs.scopone_scientifico).

  Returns:
    f32[N_CAPTURE_CHANNEL, 80].
  """
  ids = jnp.arange(N_CARD)
  rank = ids % N_RANK + 1
  table = jnp.asarray(info["table"])
  # pylint: disable-next=protected-access
  valid, sets = jax.vmap(lambda c: game._options(table, c))(ids)
  sweeps = jnp.any(valid & jnp.all(sets == table[None, None, :], axis=-1), -1)
  extra = jnp.concatenate([
      (rank[None, :] == jnp.arange(1, N_RANK + 1)[:, None]).astype(F32),
      jnp.stack([valid.any(axis=-1), sweeps & table.any()]).astype(F32),
  ])
  extra = jnp.concatenate([extra, extra], axis=1)
  out = jnp.concatenate([card_planes(info), extra])
  assert out.shape == (N_CAPTURE_CHANNEL, N_TOKEN)
  return out


CAPTURE_PLANES_ENCODER = registry.register(
    registry.Encoder(
        name=CAPTURE_NAME,
        game=scopone_scientifico.ScoponeScientificoEnv.name,
        shape=(N_CAPTURE_CHANNEL, N_TOKEN),
        dtype=F32,
        fn=capture_planes,
        reference="",
    )
)
