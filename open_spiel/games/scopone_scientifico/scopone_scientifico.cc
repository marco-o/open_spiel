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

#include "open_spiel/games/scopone_scientifico/scopone_scientifico.h"

#include <algorithm>
#include <array>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace scopone_scientifico {
namespace {

const GameType kGameType{
    /*short_name=*/"scopone_scientifico",
    /*long_name=*/"Scopone Scientifico",
    GameType::Dynamics::kSequential,
    GameType::ChanceMode::kExplicitStochastic,
    GameType::Information::kImperfectInformation,
    GameType::Utility::kZeroSum,
    GameType::RewardModel::kTerminal,
    /*max_num_players=*/kNumPlayers,
    /*min_num_players=*/kNumPlayers,
    /*provides_information_state_string=*/true,
    /*provides_information_state_tensor=*/true,
    /*provides_observation_string=*/true,
    /*provides_observation_tensor=*/true,
    /*parameter_specification=*/{}};

std::shared_ptr<const Game> Factory(const GameParameters& params) {
  return std::shared_ptr<const Game>(new ScoponeGame(params));
}

REGISTER_SPIEL_GAME(kGameType, Factory);

RegisterSingleTensorObserver single_tensor(kGameType.short_name);

constexpr char kRankChars[] = "A234567FCR";
constexpr char kSuitChars[] = "BCDS";
const std::array<const char*, kNumSuits> kSuitNames = {"Bastoni", "Coppe",
                                                        "Denari", "Spade"};

// Primiera value of a rank in half points: Asso 5.5, 2..7 face value, the
// pictures do not count.
int PrimieraHalves(int rank) {
  if (rank == 1) return 11;
  if (rank <= 7) return 2 * rank;
  return 0;
}

// All subsets of `table` (distinct ranks, sorted by card id) whose ranks sum
// to `target`. Each subset is sorted by card id.
void SumSubsets(const std::vector<int>& table, int start, int target,
                std::vector<int>* current,
                std::vector<std::vector<int>>* out) {
  if (target == 0) {
    out->push_back(*current);
    return;
  }
  for (int i = start; i < table.size(); ++i) {
    int rank = CardRank(table[i]);
    if (rank > target) continue;
    current->push_back(table[i]);
    SumSubsets(table, i + 1, target - rank, current, out);
    current->pop_back();
  }
}

}  // namespace

std::string CardString(int card) {
  SPIEL_CHECK_GE(card, 0);
  SPIEL_CHECK_LT(card, kNumCards);
  return std::string{kRankChars[CardRank(card) - 1],
                     kSuitChars[CardSuit(card)]};
}

ScoponeState::ScoponeState(std::shared_ptr<const Game> game)
    : State(std::move(game)) {
  owner_.fill(-1);
  pile_.fill(-1);
}

Player ScoponeState::CurrentPlayer() const {
  if (IsTerminal()) return kTerminalPlayerId;
  if (IsDealing()) return kChancePlayerId;
  return current_player_;
}

std::string ScoponeState::ActionToString(Player player, Action action) const {
  if (player == kChancePlayerId) {
    return absl::StrCat("Deal ", CardString(action));
  }
  if (action >= kFirstTakeAction) {
    return absl::StrCat("Take ", CardString(action - kFirstTakeAction));
  }
  return CardString(action);
}

std::vector<int> ScoponeState::Hand(Player player) const {
  std::vector<int> hand;
  for (int card = 0; card < kNumCards; ++card) {
    if (owner_[card] == player && !played_[card]) hand.push_back(card);
  }
  return hand;
}

std::string ScoponeState::CardsString(const std::vector<int>& cards) const {
  if (cards.empty()) return "-";
  std::vector<std::string> parts;
  parts.reserve(cards.size());
  for (int card : cards) parts.push_back(CardString(card));
  return absl::StrJoin(parts, " ");
}

std::string ScoponeState::PlaysString() const {
  std::string str;
  for (const Play& play : plays_) {
    absl::StrAppend(&str, "  P", play.player, ": ", CardString(play.card));
    if (!play.taken.empty()) {
      absl::StrAppend(&str, " takes ", CardsString(play.taken));
    }
    if (play.scopa) absl::StrAppend(&str, " SCOPA");
    absl::StrAppend(&str, "\n");
  }
  return str;
}

std::string ScoponeState::ScoreString() const {
  std::string str;
  for (int team = 0; team < kNumTeams; ++team) {
    const TeamScore& s = scores_[team];
    absl::StrAppend(&str, "Pair ", team, (team == 0 ? " (P0+P2)" : " (P1+P3)"),
                    ": scope ", s.scope, ", settebello ", s.settebello,
                    ", carte ", s.carte, " (", s.num_cards, ")", ", denari ",
                    s.denari, " (", s.num_denari, ")", ", primiera ",
                    s.primiera, " (", s.primiera_halves / 2,
                    (s.primiera_halves % 2 ? ".5" : ""), ")", ", napoli ",
                    s.napoli, " = ", s.Total(), "\n");
  }
  return str;
}

std::string ScoponeState::ToString() const {
  std::string str;
  for (Player p = 0; p < kNumPlayers; ++p) {
    absl::StrAppend(&str, "P", p, (p == kDealer ? " (dealer)" : ""), ": ",
                    CardsString(Hand(p)), "\n");
  }
  absl::StrAppend(&str, "Table: ", CardsString(table_), "\n");
  for (int team = 0; team < kNumTeams; ++team) {
    std::vector<int> pile;
    for (int card = 0; card < kNumCards; ++card) {
      if (pile_[card] == team) pile.push_back(card);
    }
    absl::StrAppend(&str, "Pile ", team, " (", pile.size(), " cards, ",
                    scope_[team], " scope): ", CardsString(pile), "\n");
  }
  if (pending_card_ >= 0) {
    absl::StrAppend(&str, "Capturing with ", CardString(pending_card_),
                    ", chosen: ", CardsString(chosen_), "\n");
  }
  absl::StrAppend(&str, "Plays:\n", PlaysString());
  if (IsTerminal()) {
    if (!leftover_.empty()) {
      absl::StrAppend(&str, "Left on table to pair ", last_taker_team_, ": ",
                      CardsString(leftover_), "\n");
    }
    absl::StrAppend(&str, ScoreString());
  }
  return str;
}

std::string ScoponeState::InformationStateString(Player player) const {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, kNumPlayers);
  std::vector<int> initial_hand;
  for (int card = 0; card < kNumCards; ++card) {
    if (owner_[card] == player) initial_hand.push_back(card);
  }
  std::string str = absl::StrCat("Player ", player, "\n");
  absl::StrAppend(&str, "Dealt: ", CardsString(initial_hand), "\n");
  absl::StrAppend(&str, "Hand: ", CardsString(Hand(player)), "\n");
  absl::StrAppend(&str, "Plays:\n", PlaysString());
  if (pending_card_ >= 0) {
    absl::StrAppend(&str, "Capturing with ", CardString(pending_card_),
                    ", chosen: ", CardsString(chosen_), "\n");
  }
  if (IsTerminal()) absl::StrAppend(&str, ScoreString());
  return str;
}

void ScoponeState::InformationStateTensor(Player player,
                                          absl::Span<float> values) const {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, kNumPlayers);
  SPIEL_CHECK_EQ(values.size(), kInformationStateTensorSize);
  std::fill(values.begin(), values.end(), 0.0f);
  auto it = values.begin();
  it[player] = 1;
  it += kNumPlayers;
  for (int card = 0; card < kNumCards; ++card) {
    if (owner_[card] == player) it[card] = 1;
  }
  it += kNumCards;
  for (int card = 0; card < kNumCards; ++card) {
    if (owner_[card] == player && !played_[card]) it[card] = 1;
  }
  it += kNumCards;
  for (int i = 0; i < plays_.size(); ++i) {
    auto play_it = it + i * kPlayTensorSize;
    play_it[plays_[i].card] = 1;
    for (int card : plays_[i].taken) play_it[kNumCards + card] = 1;
  }
  it += kNumCards * kPlayTensorSize;
  if (pending_card_ >= 0) it[pending_card_] = 1;
  it += kNumCards;
  for (int card : chosen_) it[card] = 1;
  it += kNumCards;
  SPIEL_CHECK_EQ(it, values.end());
}

std::string ScoponeState::ObservationString(Player player) const {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, kNumPlayers);
  int team = TeamOf(player);
  std::string str = absl::StrCat("Player ", player, "\n");
  absl::StrAppend(&str, "Hand: ", CardsString(Hand(player)), "\n");
  absl::StrAppend(&str, "Table: ", CardsString(table_), "\n");
  std::array<std::vector<int>, kNumTeams> piles;
  for (int card = 0; card < kNumCards; ++card) {
    if (pile_[card] >= 0) piles[pile_[card]].push_back(card);
  }
  absl::StrAppend(&str, "Own pile (", scope_[team],
                  " scope): ", CardsString(piles[team]), "\n");
  absl::StrAppend(&str, "Other pile (", scope_[1 - team],
                  " scope): ", CardsString(piles[1 - team]), "\n");
  if (pending_card_ >= 0) {
    absl::StrAppend(&str, "Capturing with ", CardString(pending_card_),
                    ", chosen: ", CardsString(chosen_), "\n");
  }
  if (IsTerminal()) absl::StrAppend(&str, ScoreString());
  return str;
}

void ScoponeState::ObservationTensor(Player player,
                                     absl::Span<float> values) const {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, kNumPlayers);
  SPIEL_CHECK_EQ(values.size(), kObservationTensorSize);
  std::fill(values.begin(), values.end(), 0.0f);
  const int team = TeamOf(player);
  auto relative = [player](Player p) {
    return (p - player + kNumPlayers) % kNumPlayers;
  };
  auto it = values.begin();
  it[player] = 1;
  it += kNumPlayers;
  if (!IsTerminal() && !IsDealing()) it[relative(current_player_)] = 1;
  it += kNumPlayers;
  for (int card = 0; card < kNumCards; ++card) {
    if (owner_[card] == player && !played_[card]) it[card] = 1;
  }
  it += kNumCards;
  for (int card : table_) it[card] = 1;
  it += kNumCards;
  for (int card = 0; card < kNumCards; ++card) {
    if (pile_[card] == team) it[card] = 1;
    if (pile_[card] == 1 - team) it[kNumCards + card] = 1;
  }
  it += 2 * kNumCards;
  for (const Play& play : plays_) {
    it[relative(play.player) * kNumCards + play.card] = 1;
  }
  // The pending card has been played but is not in plays_ yet.
  if (pending_card_ >= 0) {
    it[relative(current_player_) * kNumCards + pending_card_] = 1;
  }
  it += kNumPlayers * kNumCards;
  if (pending_card_ >= 0) it[pending_card_] = 1;
  it += kNumCards;
  for (int card : chosen_) it[card] = 1;
  it += kNumCards;
  it[std::min(scope_[team], kMaxScopeOneHot - 1)] = 1;
  it += kMaxScopeOneHot;
  it[std::min(scope_[1 - team], kMaxScopeOneHot - 1)] = 1;
  it += kMaxScopeOneHot;
  if (last_taker_team_ >= 0) it[last_taker_team_ == team ? 0 : 1] = 1;
  it += kNumTeams;
  SPIEL_CHECK_EQ(it, values.end());
}

std::unique_ptr<State> ScoponeState::Clone() const {
  return std::unique_ptr<State>(new ScoponeState(*this));
}

std::vector<std::pair<Action, double>> ScoponeState::ChanceOutcomes() const {
  SPIEL_CHECK_TRUE(IsDealing());
  std::vector<std::pair<Action, double>> outcomes;
  const double p = 1.0 / (kNumCards - num_dealt_);
  for (int card = 0; card < kNumCards; ++card) {
    if (owner_[card] < 0) outcomes.emplace_back(card, p);
  }
  return outcomes;
}

std::vector<const std::vector<int>*> ScoponeState::RemainingOptions() const {
  std::vector<const std::vector<int>*> remaining;
  for (const std::vector<int>& option : options_) {
    if (option.size() >= chosen_.size() &&
        std::equal(chosen_.begin(), chosen_.end(), option.begin())) {
      remaining.push_back(&option);
    }
  }
  return remaining;
}

std::vector<Action> ScoponeState::LegalActions() const {
  if (IsTerminal()) return {};
  if (IsDealing()) return LegalChanceOutcomes();
  std::vector<Action> actions;
  if (pending_card_ >= 0) {
    for (const std::vector<int>* option : RemainingOptions()) {
      actions.push_back(kFirstTakeAction + (*option)[chosen_.size()]);
    }
    std::sort(actions.begin(), actions.end());
    actions.erase(std::unique(actions.begin(), actions.end()), actions.end());
    return actions;
  }
  for (int card : Hand(current_player_)) actions.push_back(card);
  return actions;
}

std::vector<std::vector<int>> ScoponeState::CaptureOptions(int card) const {
  const int rank = CardRank(card);
  for (int table_card : table_) {
    if (CardRank(table_card) == rank) return {{table_card}};
  }
  std::vector<std::vector<int>> options;
  std::vector<int> current;
  SumSubsets(table_, 0, rank, &current, &options);
  return options;
}

void ScoponeState::DoApplyAction(Action action) {
  if (IsDealing()) {
    SPIEL_CHECK_GE(action, 0);
    SPIEL_CHECK_LT(action, kNumCards);
    SPIEL_CHECK_EQ(owner_[action], -1);
    owner_[action] = num_dealt_ % kNumPlayers;
    ++num_dealt_;
    if (!IsDealing()) current_player_ = (kDealer + 1) % kNumPlayers;
    return;
  }
  if (pending_card_ >= 0) {
    SPIEL_CHECK_GE(action, kFirstTakeAction);
    chosen_.push_back(action - kFirstTakeAction);
    AdvanceCapture();
    return;
  }
  SPIEL_CHECK_LT(action, kNumCards);
  SPIEL_CHECK_EQ(owner_[action], current_player_);
  SPIEL_CHECK_FALSE(played_[action]);
  PlayCard(action);
}

void ScoponeState::PlayCard(int card) {
  played_[card] = true;
  ++num_played_;
  options_ = CaptureOptions(card);
  if (options_.empty()) {
    table_.insert(std::lower_bound(table_.begin(), table_.end(), card), card);
    plays_.push_back(Play{current_player_, card, {}, false});
    EndTurn();
    return;
  }
  pending_card_ = card;
  chosen_.clear();
  AdvanceCapture();
}

void ScoponeState::AdvanceCapture() {
  while (true) {
    std::vector<const std::vector<int>*> remaining = RemainingOptions();
    SPIEL_CHECK_FALSE(remaining.empty());
    if (remaining.size() == 1) {
      std::vector<int> taken = *remaining[0];
      TakeCards(taken);
      return;
    }
    // Several sets remain: they all extend chosen_ (no set is a subset of
    // another, as all ranks are positive and the sums are equal). If they
    // all continue with the same card, choose it automatically.
    const int next = (*remaining[0])[chosen_.size()];
    for (const std::vector<int>* option : remaining) {
      if ((*option)[chosen_.size()] != next) return;  // a real choice
    }
    chosen_.push_back(next);
  }
}

void ScoponeState::TakeCards(const std::vector<int>& taken) {
  const int team = TeamOf(current_player_);
  for (int card : taken) {
    auto it = std::find(table_.begin(), table_.end(), card);
    SPIEL_CHECK_TRUE(it != table_.end());
    table_.erase(it);
    pile_[card] = team;
  }
  pile_[pending_card_] = team;
  last_taker_team_ = team;
  // Clearing the table on the last play of the hand is not a scopa.
  const bool scopa = table_.empty() && num_played_ < kNumCards;
  if (scopa) ++scope_[team];
  plays_.push_back(Play{current_player_, pending_card_, taken, scopa});
  pending_card_ = -1;
  options_.clear();
  chosen_.clear();
  EndTurn();
}

void ScoponeState::EndTurn() {
  if (num_played_ == kNumCards) {
    ScoreHand();
    return;
  }
  current_player_ = (current_player_ + 1) % kNumPlayers;
}

void ScoponeState::ScoreHand() {
  // Cards left on the table go to the pair that made the last take.
  if (last_taker_team_ >= 0) {
    leftover_ = table_;
    for (int card : table_) pile_[card] = last_taker_team_;
    table_.clear();
  }
  for (int team = 0; team < kNumTeams; ++team) {
    TeamScore& s = scores_[team];
    s.scope = scope_[team];
    std::array<int, kNumSuits> best{};
    for (int card = 0; card < kNumCards; ++card) {
      if (pile_[card] != team) continue;
      ++s.num_cards;
      if (CardSuit(card) == kDenari) ++s.num_denari;
      best[CardSuit(card)] =
          std::max(best[CardSuit(card)], PrimieraHalves(CardRank(card)));
    }
    for (int halves : best) s.primiera_halves += halves;
    s.settebello = pile_[MakeCard(kDenari, 7)] == team ? 1 : 0;
    int run = 0;
    while (run < kNumRanks && pile_[MakeCard(kDenari, run + 1)] == team) {
      ++run;
    }
    s.napoli = run >= 3 ? run : 0;
  }
  auto majority = [this](int TeamScore::*count, int TeamScore::*point) {
    const int a = scores_[0].*count;
    const int b = scores_[1].*count;
    if (a > b) scores_[0].*point = 1;
    if (b > a) scores_[1].*point = 1;
  };
  majority(&TeamScore::num_cards, &TeamScore::carte);
  majority(&TeamScore::num_denari, &TeamScore::denari);
  majority(&TeamScore::primiera_halves, &TeamScore::primiera);
}

std::vector<double> ScoponeState::Returns() const {
  if (!IsTerminal()) return std::vector<double>(kNumPlayers, 0.0);
  std::vector<double> returns(kNumPlayers);
  for (Player p = 0; p < kNumPlayers; ++p) {
    const int team = TeamOf(p);
    returns[p] = scores_[team].Total() - scores_[1 - team].Total();
  }
  return returns;
}

std::unique_ptr<State> ScoponeState::ResampleFromInfostate(
    int player_id, std::function<double()> rng) const {
  // Cards known to be (or have been) in each hand: the observer's own hand
  // and the cards the others have played (including a pending card).
  std::array<std::vector<int>, kNumPlayers> hands;
  std::array<bool, kNumCards> known{};
  for (int card = 0; card < kNumCards; ++card) {
    if (owner_[card] == player_id ||
        (owner_[card] >= 0 && played_[card])) {
      hands[owner_[card]].push_back(card);
      known[card] = true;
    }
  }
  std::vector<int> unknown;
  for (int card = 0; card < kNumCards; ++card) {
    if (!known[card]) unknown.push_back(card);
  }
  // Fisher-Yates shuffle of the unknown cards using rng.
  for (int i = static_cast<int>(unknown.size()) - 1; i > 0; --i) {
    int j = std::min(i, static_cast<int>(rng() * (i + 1)));
    std::swap(unknown[i], unknown[j]);
  }
  // Number of cards dealt so far to each player.
  std::array<int, kNumPlayers> num_dealt{};
  for (int k = 0; k < num_dealt_; ++k) ++num_dealt[k % kNumPlayers];
  int next_unknown = 0;
  for (Player p = 0; p < kNumPlayers; ++p) {
    while (hands[p].size() < num_dealt[p]) {
      hands[p].push_back(unknown[next_unknown++]);
    }
  }
  std::unique_ptr<State> state = game_->NewInitialState();
  std::array<int, kNumPlayers> next_card{};
  for (int k = 0; k < num_dealt_; ++k) {
    Player p = k % kNumPlayers;
    state->ApplyAction(hands[p][next_card[p]++]);
  }
  for (int i = num_dealt_; i < history_.size(); ++i) {
    state->ApplyAction(history_[i].action);
  }
  return state;
}

ScoponeGame::ScoponeGame(const GameParameters& params)
    : Game(kGameType, params) {}

std::unique_ptr<State> ScoponeGame::NewInitialState() const {
  return std::unique_ptr<State>(new ScoponeState(shared_from_this()));
}

}  // namespace scopone_scientifico
}  // namespace open_spiel
