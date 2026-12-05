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

"""Scopone Scientifico in pure JAX: OpenSpiel's ``scopone_scientifico``.

Four players in two pairs (seats 0 and 2 against seats 1 and 3), a 40-card
Italian deck, one hand. Encodings are OpenSpiel's
(games/scopone_scientifico), so actions, chance outcomes, players, returns
and both tensors compare with it without translation:

- card = suit * 10 + rank - 1, suit 0..3 = Bastoni, Coppe, Denari, Spade,
  rank 1..10 = Asso, 2..7, Fante, Cavallo, Re;
- actions 0..39 are cards (dealt by chance, played by players), 40 + card
  takes that table card while a capture is chosen.

Rules (OpenSpiel's scopone_scientifico.cc). Chance deals the 40 cards one
at a time, card k to seat k % 4; seat 0 plays first and play goes 0, 1, 2,
3. A played card takes the table card of its rank if there is one; else one
of the sets of table cards whose ranks sum to its rank, which the player
chooses; else it stays on the table. The table never holds two cards of one
rank, so a capture is a set of distinct ranks: for each rank there is a
fixed list of rank sets summing to it (32 in all), and a capture is one
whose ranks are all on the table.

Choosing a capture: the player names the taken cards one at a time, in
increasing card id. A step where every capture still possible continues
with the same card is taken automatically, and the capture completes as
soon as one set remains. Taken cards go to the pair's pile; taking the whole
table is a scopa unless it is the last play. At the end the table goes to
the last pair to take. Returns are each pair's points minus the other's:
scope, settebello, carte (> 20 cards), denari (> 5), primiera (best card
<= 7 per suit, Asso 5.5, compared in half points), napoli (Asso, 2, 3 of
Denari and every further Denaro in unbroken rank order).

Tensors are OpenSpiel's, element for element: the information state is the
seat, the cards dealt to it, its hand, every play in order (the card and
the cards it took) and the capture being chosen; the observation is the
seat, the seat to move (relative), the hand, the table, both piles (own
first), the cards each seat has played (relative), the capture being chosen,
each pair's scope (one-hot, own first) and the last pair to take.
"""

import itertools
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from open_spiel.python.jax.games import game as game_lib
from open_spiel.python.jax.games import interop

NUM_PLAYERS = 4
NUM_TEAMS = 2
NUM_SUITS = 4
NUM_RANKS = 10
NUM_CARDS = 40
HAND_SIZE = 10
DEALER = 3
DENARI = 2
FIRST_TAKE_ACTION = NUM_CARDS
NUM_DISTINCT_ACTIONS = 2 * NUM_CARDS
MAX_GAME_LENGTH = NUM_CARDS * 5
# 19 scope, settebello, carte, denari, primiera and a full napoli (10).
MAX_POINTS = 19 + 4 + 10

PLAY_SLOT_SIZE = 2 * NUM_CARDS
INFO_STATE_SIZE = (
    NUM_PLAYERS + 2 * NUM_CARDS + NUM_CARDS * PLAY_SLOT_SIZE + 2 * NUM_CARDS
)
MAX_SCOPE_ONE_HOT = 20
OBS_SIZE = (
    2 * NUM_PLAYERS
    + 4 * NUM_CARDS
    + NUM_PLAYERS * NUM_CARDS
    + 2 * NUM_CARDS
    + 2 * MAX_SCOPE_ONE_HOT
    + NUM_TEAMS
)


def _sum_rank_sets() -> tuple[np.ndarray, np.ndarray]:
  """Every set of two or more distinct ranks summing to a rank <= 10.

  Returns:
    (masks, targets): bool[n, 10] (rank r at index r - 1) and i32[n].
  """
  masks, targets = [], []
  for target in range(1, NUM_RANKS + 1):
    for size in range(2, NUM_RANKS + 1):
      for ranks in itertools.combinations(range(1, target), size):
        if sum(ranks) == target:
          mask = np.zeros(NUM_RANKS, dtype=bool)
          mask[[r - 1 for r in ranks]] = True
          masks.append(mask)
          targets.append(target)
  return np.stack(masks), np.asarray(targets, dtype=np.int32)


_SUM_MASKS_NP, _SUM_TARGETS_NP = _sum_rank_sets()
NUM_SUM_SETS = len(_SUM_TARGETS_NP)  # 32
# The capture sets of a play: the sum sets, then the card of the same rank.
NUM_OPTIONS = NUM_SUM_SETS + 1
# Enough automatic steps for any capture: a set has at most 4 cards.
_ADVANCE_STEPS = 5

# Primiera value in half points of each rank: Asso 11, 2..7 twice the rank,
# the pictures 0.
_PRIMIERA_HALVES_NP = np.array(
    [11, 4, 6, 8, 10, 12, 14, 0, 0, 0], dtype=np.int32
)


class GameState(NamedTuple):
  """A scopone scientifico hand.

  Attributes:
    owner: i8[40], the seat each card was dealt to, -1 before.
    played: bool[40], cards played (a pending card included).
    table: bool[40], cards on the table.
    pile: i8[40], the pair that took each card, -1 for none.
    n_dealt: i32[].
    n_played: i32[], cards played (a pending card included).
    current_player: i32[], the seat to move (meaningful once dealt).
    pending: i32[], the card whose capture is being chosen, -1 for none.
    chosen: bool[40], the cards chosen so far for that capture.
    n_plays: i32[], finished plays.
    play_card: i8[40], the card of each finished play, -1 for none.
    play_taken: bool[40, 40], the cards each finished play took.
    scope: i32[2], each pair's scope.
    last_taker: i32[], the last pair to take, -1 for none.
  """

  owner: jax.Array
  played: jax.Array
  table: jax.Array
  pile: jax.Array
  n_dealt: jax.Array
  n_played: jax.Array
  current_player: jax.Array
  pending: jax.Array
  chosen: jax.Array
  n_plays: jax.Array
  play_card: jax.Array
  play_taken: jax.Array
  scope: jax.Array
  last_taker: jax.Array


def _i32(v) -> jax.Array:
  return jnp.asarray(v, dtype=jnp.int32)


def _where_tree(cond, x, y):
  """`x` where `cond`, else `y`, leaf by leaf."""
  return jax.tree.map(lambda a, b: jnp.where(cond, a, b), x, y)


def card_rank(card):
  """The rank 1..10 of `card`."""
  return card % NUM_RANKS + 1


def card_suit(card):
  """The suit 0..3 of `card`."""
  return card // NUM_RANKS


def _options(table: jax.Array, card) -> tuple[jax.Array, jax.Array]:
  """The capture sets of playing `card` onto `table`.

  Args:
    table: bool[40].
    card: i32[], the played card.

  Returns:
    (valid, sets): bool[33], whether each capture set is possible, and
    bool[33, 40], its cards.
  """
  by_rank = table.reshape(NUM_SUITS, NUM_RANKS)  # [suit, rank - 1]
  on_table = by_rank.any(axis=0)  # bool[10]
  # The one card of each rank on the table (any suit when absent).
  suit_of_rank = jnp.argmax(by_rank, axis=0)  # i32[10]
  rank_card = suit_of_rank * NUM_RANKS + jnp.arange(NUM_RANKS)  # i32[10]
  rank_card_set = jax.nn.one_hot(rank_card, NUM_CARDS, dtype=jnp.bool_)
  rank = card_rank(card)
  match = on_table[rank - 1]
  masks = jnp.asarray(_SUM_MASKS_NP)
  targets = jnp.asarray(_SUM_TARGETS_NP)
  sum_valid = (
      ~match
      & (targets == rank)
      & jnp.all(~masks | on_table[None, :], axis=1)
  )
  sum_sets = jnp.any(masks[:, :, None] & rank_card_set[None, :, :], axis=1)
  valid = jnp.concatenate([sum_valid, match[None]])
  sets = jnp.concatenate([sum_sets, rank_card_set[rank - 1][None, :]])
  return valid, sets


def _prefix_remaining(
    valid: jax.Array, sets: jax.Array, chosen: jax.Array
) -> tuple[jax.Array, jax.Array]:
  """The capture sets that still extend the chosen cards, and their next card.

  The chosen cards are the lowest cards of the set (they are picked in
  increasing card id), so a set remains when it holds them all and no card
  of its rest is below the highest chosen.

  Args:
    valid: bool[33], the possible capture sets (`_options`).
    sets: bool[33, 40], their cards.
    chosen: bool[40], the cards chosen so far.

  Returns:
    (remaining, nxt): bool[33]; i32[33], the lowest card of each set not
    chosen yet (40 when none).
  """
  ids = jnp.arange(NUM_CARDS)
  holds_chosen = jnp.all(~chosen[None, :] | sets, axis=1)
  rest = sets & ~chosen[None, :]
  nxt = jnp.min(jnp.where(rest, ids[None, :], NUM_CARDS), axis=1)
  top_chosen = jnp.max(jnp.where(chosen, ids, -1))
  return valid & holds_chosen & (nxt > top_chosen), nxt


def _remaining(s: GameState) -> tuple[jax.Array, jax.Array]:
  """`_prefix_remaining` of the capture being chosen in `s`."""
  valid, sets = _options(s.table, jnp.maximum(s.pending, 0))
  return _prefix_remaining(valid, sets, s.chosen)


class ScoponeScientifico(game_lib.Game, interop.PyspielInterop):
  """OpenSpiel scopone_scientifico (module doc); it has no parameters."""

  def __init__(self):
    self.params = {}

  @property
  def num_actions(self) -> int:
    """The 40 cards, then 40 takes."""
    return NUM_DISTINCT_ACTIONS

  @property
  def num_players(self) -> int:
    """Four seats."""
    return NUM_PLAYERS

  @property
  def obs_shape(self) -> tuple[int, ...]:
    """OpenSpiel's observation tensor shape."""
    return (OBS_SIZE,)

  @property
  def info_state_shape(self) -> tuple[int, ...]:
    """OpenSpiel's information-state tensor shape."""
    return (INFO_STATE_SIZE,)

  @property
  def max_chance_outcomes(self) -> int:
    """The 40 cards."""
    return NUM_CARDS

  @property
  def max_game_length(self) -> int:
    """OpenSpiel's MaxGameLength."""
    return MAX_GAME_LENGTH

  def new_initial_state(self) -> GameState:
    """The state before the first card is dealt (a chance node)."""
    return GameState(
        owner=jnp.full((NUM_CARDS,), -1, jnp.int8),
        played=jnp.zeros((NUM_CARDS,), jnp.bool_),
        table=jnp.zeros((NUM_CARDS,), jnp.bool_),
        pile=jnp.full((NUM_CARDS,), -1, jnp.int8),
        n_dealt=_i32(0),
        n_played=_i32(0),
        current_player=_i32(0),
        pending=_i32(-1),
        chosen=jnp.zeros((NUM_CARDS,), jnp.bool_),
        n_plays=_i32(0),
        play_card=jnp.full((NUM_CARDS,), -1, jnp.int8),
        play_taken=jnp.zeros((NUM_CARDS, NUM_CARDS), jnp.bool_),
        scope=jnp.zeros((NUM_TEAMS,), jnp.int32),
        last_taker=_i32(-1),
    )

  # -- transitions --------------------------------------------------------

  def _deal_step(self, s: GameState, card) -> GameState:
    """Deals `card` to seat n_dealt % 4."""
    return s._replace(
        owner=s.owner.at[card].set((s.n_dealt % NUM_PLAYERS).astype(jnp.int8)),
        n_dealt=s.n_dealt + 1,
        current_player=_i32((DEALER + 1) % NUM_PLAYERS),
    )

  def _end_turn(self, s: GameState) -> GameState:
    """Passes the turn on; after the last play, gives the table away."""
    over = s.n_played == NUM_CARDS
    give = over & (s.last_taker >= 0)
    pile = jnp.where(give & s.table, s.last_taker.astype(jnp.int8), s.pile)
    return s._replace(
        pile=pile,
        table=jnp.where(give, False, s.table),
        current_player=jnp.where(
            over, s.current_player, (s.current_player + 1) % NUM_PLAYERS
        ),
    )

  def _record_play(self, s: GameState, card, taken) -> GameState:
    k = s.n_plays
    return s._replace(
        play_card=s.play_card.at[k].set(card.astype(jnp.int8)),
        play_taken=s.play_taken.at[k].set(taken),
        n_plays=k + 1,
    )

  def _take(self, s: GameState, taken: jax.Array) -> GameState:
    """Completes the pending capture taking the cards `taken`."""
    team = s.current_player % NUM_TEAMS
    card = jnp.maximum(s.pending, 0)
    gained = taken | jax.nn.one_hot(card, NUM_CARDS, dtype=jnp.bool_)
    table = s.table & ~taken
    scopa = ~table.any() & (s.n_played < NUM_CARDS)
    s = s._replace(
        table=table,
        pile=jnp.where(gained, team.astype(jnp.int8), s.pile),
        last_taker=team,
        scope=s.scope.at[team].add(scopa.astype(jnp.int32)),
        pending=_i32(-1),
        chosen=jnp.zeros((NUM_CARDS,), jnp.bool_),
    )
    s = self._record_play(s, card, taken)
    return self._end_turn(s)

  def _advance(self, s: GameState) -> GameState:
    """Applies forced choices; completes the capture when one set is left.

    The capture sets are computed once; the loop only extends the chosen
    prefix, and the capture is applied once at the end. A state with no
    capture pending is returned unchanged.

    Args:
      s: The state.

    Returns:
      The state after the forced choices (and the capture, if complete).
    """
    valid, sets = _options(s.table, jnp.maximum(s.pending, 0))
    chosen = s.chosen
    done = jnp.asarray(False)
    taken = jnp.zeros((NUM_CARDS,), jnp.bool_)
    for _ in range(_ADVANCE_STEPS):
      remaining, nxt = _prefix_remaining(valid, sets, chosen)
      count = remaining.sum()
      first_next = jnp.min(jnp.where(remaining, nxt, NUM_CARDS))
      same_next = jnp.all(~remaining | (nxt == first_next))
      unique = jnp.any(sets & remaining[:, None], axis=0)
      taken = jnp.where(~done & (count == 1), unique, taken)
      done = done | (count == 1)
      forced = ~done & (count > 1) & same_next
      chosen = jnp.where(
          forced,
          chosen.at[jnp.minimum(first_next, NUM_CARDS - 1)].set(True),
          chosen,
      )
    choosing = s.pending >= 0
    return _where_tree(
        choosing & done,
        self._take(s, taken),
        _where_tree(choosing, s._replace(chosen=chosen), s),
    )

  def apply_action(self, state: GameState, action: jax.Array) -> GameState:
    """Applies a chance outcome or the current player's action.

    A terminal state is returned unchanged; the action is not validated.

    Args:
      state: The current state.
      action: The chance outcome or action.

    Returns:
      The next state.
    """
    a = _i32(action)
    card = jnp.clip(a, 0, NUM_CARDS - 1)
    take = jnp.clip(a - FIRST_TAKE_ACTION, 0, NUM_CARDS - 1)
    no_cards = jnp.zeros((NUM_CARDS,), jnp.bool_)
    # A card played: it stays on the table, or a capture starts.
    played = state._replace(
        played=state.played.at[card].set(True), n_played=state.n_played + 1
    )
    valid, _ = _options(state.table, card)
    left = self._end_turn(
        self._record_play(
            played._replace(table=state.table.at[card].set(True)),
            card,
            no_cards,
        )
    )
    after_play = _where_tree(
        valid.any(), played._replace(pending=card, chosen=no_cards), left
    )
    # A table card chosen for the pending capture.
    after_take = state._replace(chosen=state.chosen.at[take].set(True))
    choosing = state.pending >= 0
    moved = self._advance(_where_tree(choosing, after_take, after_play))
    dealing = state.n_dealt < NUM_CARDS
    nxt = _where_tree(dealing, self._deal_step(state, card), moved)
    return _where_tree(self.is_terminal(state), state, nxt)

  # -- queries ------------------------------------------------------------

  def legal_actions_mask(self, state: GameState) -> jax.Array:
    """OpenSpiel's LegalActions as a mask.

    Args:
      state: The current state.

    Returns:
      bool[80]: the undealt cards at a chance node, the hand when playing,
      the next possible table cards (as take actions) when choosing.
    """
    undealt = state.owner < 0
    hand = (state.owner == state.current_player) & ~state.played
    remaining, nxt = _remaining(state)
    nexts = jnp.any(
        jax.nn.one_hot(nxt, NUM_CARDS, dtype=jnp.bool_) & remaining[:, None],
        axis=0,
    )
    none = jnp.zeros((NUM_CARDS,), jnp.bool_)
    cards = jnp.where(
        state.n_dealt < NUM_CARDS,
        undealt,
        jnp.where(state.pending >= 0, none, hand),
    )
    takes = jnp.where(
        (state.n_dealt >= NUM_CARDS) & (state.pending >= 0), nexts, none
    )
    mask = jnp.concatenate([cards, takes])
    return mask & ~self.is_terminal(state)

  def chance_outcomes(self, state: GameState) -> jax.Array:
    """Uniform over the undealt cards.

    Args:
      state: The current state.

    Returns:
      f32[40].
    """
    undealt = (state.owner < 0).astype(jnp.float32)
    return undealt / jnp.maximum(undealt.sum(), 1.0)

  def current_player(self, state: GameState) -> jax.Array:
    """The seat to move, CHANCE_PLAYER_ID while dealing, TERMINAL at the end.

    Args:
      state: The current state.

    Returns:
      i32[].
    """
    return jnp.where(
        self.is_terminal(state),
        game_lib.TERMINAL_PLAYER_ID,
        jnp.where(
            state.n_dealt < NUM_CARDS,
            game_lib.CHANCE_PLAYER_ID,
            state.current_player,
        ),
    ).astype(jnp.int32)

  def is_terminal(self, state: GameState) -> jax.Array:
    """Whether every card is played and no capture is pending.

    Args:
      state: The current state.

    Returns:
      bool[].
    """
    return (state.n_played == NUM_CARDS) & (state.pending < 0)

  def is_chance_node(self, state: GameState) -> jax.Array:
    """Whether a card is being dealt.

    Args:
      state: The current state.

    Returns:
      bool[].
    """
    return state.n_dealt < NUM_CARDS

  def team_points(self, state: GameState) -> jax.Array:
    """Each pair's points, as OpenSpiel scores a finished hand.

    Args:
      state: A terminal state.

    Returns:
      i32[2].
    """
    teams = jnp.arange(NUM_TEAMS)
    mine = state.pile[None, :] == teams[:, None]  # bool[2, 40]
    num_cards = mine.sum(axis=1)
    by_suit = mine.reshape(NUM_TEAMS, NUM_SUITS, NUM_RANKS)
    num_denari = by_suit[:, DENARI, :].sum(axis=1)
    halves = jnp.asarray(_PRIMIERA_HALVES_NP)
    primiera = jnp.max(jnp.where(by_suit, halves, 0), axis=2).sum(axis=1)
    settebello = by_suit[:, DENARI, 6].astype(jnp.int32)
    run = jnp.cumprod(by_suit[:, DENARI, :].astype(jnp.int32), axis=1).sum(
        axis=1
    )
    napoli = jnp.where(run >= 3, run, 0)

    def majority(count):
      return jnp.stack([count[0] > count[1], count[1] > count[0]]).astype(
          jnp.int32
      )

    return (
        state.scope
        + settebello
        + majority(num_cards)
        + majority(num_denari)
        + majority(primiera)
        + napoli
    )

  def returns(self, state: GameState) -> jax.Array:
    """Each seat's pair points minus the other pair's; zeros before the end.

    Args:
      state: The current state.

    Returns:
      f32[4].
    """
    points = self.team_points(state)
    diff = (points[0] - points[1]).astype(jnp.float32)
    seats = jnp.array([diff, -diff, diff, -diff])
    return jnp.where(self.is_terminal(state), seats, 0.0) + 0.0

  def information_state_tensor(
      self, state: GameState, observing_player: jax.Array
  ) -> jax.Array:
    """OpenSpiel's information-state tensor (module doc).

    Args:
      state: The current state.
      observing_player: The observing seat.

    Returns:
      f32[3364].
    """
    seat = _i32(observing_player)
    dealt = state.owner == seat
    slots = jnp.arange(NUM_CARDS) < state.n_plays
    play_cards = jax.nn.one_hot(
        jnp.where(slots, state.play_card, -1), NUM_CARDS, dtype=jnp.float32
    )
    play_taken = (state.play_taken & slots[:, None]).astype(jnp.float32)
    plays = jnp.concatenate([play_cards, play_taken], axis=1).reshape(-1)
    pending = jax.nn.one_hot(state.pending, NUM_CARDS, dtype=jnp.float32)
    return jnp.concatenate([
        jax.nn.one_hot(seat, NUM_PLAYERS, dtype=jnp.float32),
        dealt.astype(jnp.float32),
        (dealt & ~state.played).astype(jnp.float32),
        plays,
        pending,
        state.chosen.astype(jnp.float32),
    ])

  def observation_tensor(
      self, state: GameState, observing_player: jax.Array
  ) -> jax.Array:
    """OpenSpiel's observation tensor (module doc).

    Args:
      state: The current state.
      observing_player: The observing seat.

    Returns:
      f32[450].
    """
    seat = _i32(observing_player)
    team = seat % NUM_TEAMS
    f32 = jnp.float32
    to_move = jnp.where(
        self.is_terminal(state) | self.is_chance_node(state),
        -1,
        (state.current_player - seat) % NUM_PLAYERS,
    )
    relative_owner = (state.owner.astype(jnp.int32) - seat) % NUM_PLAYERS
    played_by = (
        state.played[None, :]
        & (relative_owner[None, :] == jnp.arange(NUM_PLAYERS)[:, None])
    ).reshape(-1)
    scope_own = jnp.minimum(state.scope[team], MAX_SCOPE_ONE_HOT - 1)
    scope_other = jnp.minimum(state.scope[1 - team], MAX_SCOPE_ONE_HOT - 1)
    last = jnp.where(
        state.last_taker < 0, -1, jnp.where(state.last_taker == team, 0, 1)
    )
    return jnp.concatenate([
        jax.nn.one_hot(seat, NUM_PLAYERS, dtype=f32),
        jax.nn.one_hot(to_move, NUM_PLAYERS, dtype=f32),
        ((state.owner == seat) & ~state.played).astype(f32),
        state.table.astype(f32),
        (state.pile == team).astype(f32),
        (state.pile == 1 - team).astype(f32),
        played_by.astype(f32),
        jax.nn.one_hot(state.pending, NUM_CARDS, dtype=f32),
        state.chosen.astype(f32),
        jax.nn.one_hot(scope_own, MAX_SCOPE_ONE_HOT, dtype=f32),
        jax.nn.one_hot(scope_other, MAX_SCOPE_ONE_HOT, dtype=f32),
        jax.nn.one_hot(last, NUM_TEAMS, dtype=f32),
    ])

  # -- pyspiel interop -----------------------------------------------------

  def state_from_os(self, os_state: Any) -> GameState:
    """The JAX state of a pyspiel state, by replaying its history.

    The two games share action ids, so the history replays unchanged.

    Args:
      os_state: The pyspiel state.

    Returns:
      The GameState.
    """
    state = self.new_initial_state()
    for action in os_state.history():
      state = self.apply_action(state, jnp.int32(action))
    return state

  def observation_from_os(self, os_state: Any, player: int) -> jax.Array:
    """OpenSpiel's observation tensor, which is this game's layout.

    Args:
      os_state: The pyspiel state.
      player: The observing player.

    Returns:
      f32[450].
    """
    return jnp.asarray(
        np.asarray(os_state.observation_tensor(player), dtype=np.float32)
    )

  def information_state_from_os(self, os_state: Any, player: int) -> jax.Array:
    """OpenSpiel's information-state tensor, which is this game's layout.

    Args:
      os_state: The pyspiel state.
      player: The observing player.

    Returns:
      f32[3364].
    """
    return jnp.asarray(
        np.asarray(
            os_state.information_state_tensor(player), dtype=np.float32
        )
    )
