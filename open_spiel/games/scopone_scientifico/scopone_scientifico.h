// Copyright 2026 DeepMind Technologies Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef OPEN_SPIEL_GAMES_SCOPONE_SCIENTIFICO_SCOPONE_SCIENTIFICO_H_
#define OPEN_SPIEL_GAMES_SCOPONE_SCIENTIFICO_SCOPONE_SCIENTIFICO_H_

// Scopone Scientifico: Italian fishing card game, 4 players in 2 pairs.
//
// Deck: 40 Italian cards, suits Bastoni, Coppe, Denari, Spade; ranks Asso (1),
// 2..7, Fante (8), Cavallo (9), Re (10).
//
// Seats: player 3 is the dealer. Pairs are {0, 2} and {1, 3}. Play goes in
// seat order 0 -> 1 -> 2 -> 3 (counterclockwise, starting at the dealer's
// right). Each player gets 10 cards and the table starts empty.
//
// A turn: the player plays a card from the hand.
//   - If a table card has the same rank, the player must take it (sums are
//     not allowed in that case).
//   - Otherwise, if one or more sets of table cards sum to the played rank,
//     the player must take one of them (and chooses which).
//   - Otherwise the card stays on the table.
// The played card and the taken cards go to the pair's pile. Taking every
// card on the table is a "scopa" (1 point), except on the very last play of
// the hand. At the end the cards left on the table go to the pair that made
// the last take.
//
// Because a card is only left on the table when no table card has its rank,
// the table never holds two cards of the same rank, so there is never a choice
// between two equal cards.
//
// Scoring at the end of the hand (per pair):
//   - Scope: 1 point each.
//   - Settebello: 1 point for the 7 of Denari.
//   - Carte: 1 point for more than 20 cards (no point on a 20-20 tie).
//   - Denari: 1 point for more than 5 Denari (no point on a 5-5 tie).
//   - Primiera: for each suit the best card of rank <= 7 counts its rank,
//     with the Asso worth 5.5 (a suit without such a card counts 0). The
//     higher sum gets 1 point (no point on a tie).
//   - Napoli: holding Asso, 2 and 3 of Denari scores 3, plus 1 for each
//     further Denaro in unbroken rank order (up to 10 with the Re).
//
// Returns are zero-sum: each player gets own pair's points minus the other
// pair's points. This implements ONE hand; the match to 11 or 21 is not
// modelled.
//
// Action encoding:
//   0..39   a card (suit * 10 + rank - 1): chance deals it / a player plays it
//   40..79  40 + card: "take this table card" while choosing a capture.
//
// Choosing a capture: when the played card has more than one possible capture,
// the player picks the taken cards one at a time in increasing card id order.
// Steps where only one card can come next are applied automatically, and the
// capture is completed as soon as only one capture set remains possible.
// The cards are dealt one at a time, card k of the deal going to player k % 4.

#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "open_spiel/spiel.h"

namespace open_spiel {
namespace scopone_scientifico {

inline constexpr int kNumPlayers = 4;
inline constexpr int kNumTeams = 2;
inline constexpr int kNumSuits = 4;
inline constexpr int kNumRanks = 10;
inline constexpr int kNumCards = kNumSuits * kNumRanks;  // 40
inline constexpr int kHandSize = 10;
inline constexpr int kDealer = 3;

enum Suit { kBastoni = 0, kCoppe = 1, kDenari = 2, kSpade = 3 };

inline constexpr int kFirstTakeAction = kNumCards;                   // 40
inline constexpr int kNumDistinctActions = kFirstTakeAction + kNumCards;  // 80

// A capture uses at most 4 distinct ranks (1 + 2 + 3 + 4 = 10), so a play
// needs at most 4 decisions for choosing the capture after the card.
inline constexpr int kMaxGameLength = kNumCards * 5;

// Max points of a pair in one hand: 19 scope (at most every second play, the
// last play excluded), settebello, carte, denari, primiera and napoli (10).
inline constexpr int kMaxPoints = 19 + 4 + 10;

// Tensor sizes.
//   Information state: player (4), initial hand (40), current hand (40),
//   the 40 plays in order (played card 40 + taken cards 40 each), pending
//   card (40), cards chosen so far for the pending capture (40).
inline constexpr int kPlayTensorSize = 2 * kNumCards;
inline constexpr int kInformationStateTensorSize =
    kNumPlayers + 2 * kNumCards + kNumCards * kPlayTensorSize + 2 * kNumCards;
//   Observation: player (4), current player relative to observer (4), hand
//   (40), table (40), own pair pile (40), other pair pile (40), cards played
//   by each seat relative to the observer (4 x 40), pending card (40), chosen
//   cards (40), scope of own / other pair as one-hot 0..19 (2 x 20), last
//   pair to take: own / other (2).
inline constexpr int kMaxScopeOneHot = 20;
inline constexpr int kObservationTensorSize =
    2 * kNumPlayers + 4 * kNumCards + kNumPlayers * kNumCards + 2 * kNumCards +
    2 * kMaxScopeOneHot + kNumTeams;

inline int CardSuit(int card) { return card / kNumRanks; }
inline int CardRank(int card) { return card % kNumRanks + 1; }  // 1..10
inline int MakeCard(int suit, int rank) { return suit * kNumRanks + rank - 1; }
inline int TeamOf(Player player) { return player % kNumTeams; }

std::string CardString(int card);

// One play of the hand: who played which card and what it took.
struct Play {
  Player player;
  int card;
  std::vector<int> taken;  // sorted by card id; empty if left on the table
  bool scopa = false;
};

// Points of one pair at the end of the hand.
struct TeamScore {
  int scope = 0;
  int settebello = 0;
  int carte = 0;
  int denari = 0;
  int primiera = 0;
  int napoli = 0;
  // Raw counts, for display.
  int num_cards = 0;
  int num_denari = 0;
  int primiera_halves = 0;  // primiera sum times 2
  int Total() const {
    return scope + settebello + carte + denari + primiera + napoli;
  }
};

class ScoponeState : public State {
 public:
  explicit ScoponeState(std::shared_ptr<const Game> game);
  ScoponeState(const ScoponeState&) = default;

  Player CurrentPlayer() const override;
  std::string ActionToString(Player player, Action action) const override;
  std::string ToString() const override;
  // The last card may still need its capture chosen.
  bool IsTerminal() const override {
    return num_played_ == kNumCards && pending_card_ < 0;
  }
  std::vector<double> Returns() const override;
  std::string InformationStateString(Player player) const override;
  void InformationStateTensor(Player player,
                              absl::Span<float> values) const override;
  std::string ObservationString(Player player) const override;
  void ObservationTensor(Player player,
                         absl::Span<float> values) const override;
  std::unique_ptr<State> Clone() const override;
  std::vector<Action> LegalActions() const override;
  std::vector<std::pair<Action, double>> ChanceOutcomes() const override;
  std::unique_ptr<State> ResampleFromInfostate(
      int player_id, std::function<double()> rng) const override;

  // Accessors (also useful for tests and front ends).
  std::vector<int> Hand(Player player) const;
  const std::vector<int>& Table() const { return table_; }
  const std::vector<Play>& Plays() const { return plays_; }
  // Pair (0 or 1) holding the card in its pile, or -1.
  int PileOf(int card) const { return pile_[card]; }
  int Scope(int team) const { return scope_[team]; }
  int PendingCard() const { return pending_card_; }
  const std::vector<int>& Chosen() const { return chosen_; }
  // Valid only once the hand is over.
  const std::array<TeamScore, kNumTeams>& Scores() const { return scores_; }

 protected:
  void DoApplyAction(Action action) override;

 private:
  bool IsDealing() const { return num_dealt_ < kNumCards; }
  std::vector<std::vector<int>> CaptureOptions(int card) const;
  // The capture sets still possible given the cards chosen so far.
  std::vector<const std::vector<int>*> RemainingOptions() const;
  // Applies forced choices; completes the capture when only one set is left.
  void AdvanceCapture();
  void PlayCard(int card);
  void TakeCards(const std::vector<int>& taken);
  void EndTurn();
  void ScoreHand();
  std::string CardsString(const std::vector<int>& cards) const;
  std::string PlaysString() const;
  std::string ScoreString() const;

  // owner_[card] = player the card was dealt to, or -1 if not dealt yet.
  std::array<Player, kNumCards> owner_;
  std::array<bool, kNumCards> played_{};
  // pile_[card] = pair that took the card, or -1.
  std::array<int, kNumCards> pile_;
  std::vector<int> table_;  // sorted by card id
  int num_dealt_ = 0;
  int num_played_ = 0;
  Player current_player_ = 0;

  // Capture being chosen: the played card, all its capture sets (each sorted
  // by card id) and the cards chosen so far (a prefix of the chosen set).
  int pending_card_ = -1;
  std::vector<std::vector<int>> options_;
  std::vector<int> chosen_;

  std::vector<Play> plays_;
  std::array<int, kNumTeams> scope_{};
  int last_taker_team_ = -1;
  std::vector<int> leftover_;  // table cards given to the last taker
  std::array<TeamScore, kNumTeams> scores_{};
};

class ScoponeGame : public Game {
 public:
  explicit ScoponeGame(const GameParameters& params);
  int NumDistinctActions() const override { return kNumDistinctActions; }
  std::unique_ptr<State> NewInitialState() const override;
  int MaxChanceOutcomes() const override { return kNumCards; }
  int NumPlayers() const override { return kNumPlayers; }
  double MinUtility() const override { return -kMaxPoints; }
  double MaxUtility() const override { return kMaxPoints; }
  std::optional<double> UtilitySum() const override { return 0; }
  int MaxGameLength() const override { return kMaxGameLength; }
  int MaxChanceNodesInHistory() const override { return kNumCards; }
  std::vector<int> InformationStateTensorShape() const override {
    return {kInformationStateTensorSize};
  }
  std::vector<int> ObservationTensorShape() const override {
    return {kObservationTensorSize};
  }
};

}  // namespace scopone_scientifico
}  // namespace open_spiel

#endif  // OPEN_SPIEL_GAMES_SCOPONE_SCIENTIFICO_SCOPONE_SCIENTIFICO_H_
