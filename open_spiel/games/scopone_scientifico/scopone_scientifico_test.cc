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
#include <memory>
#include <random>
#include <vector>

#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"
#include "open_spiel/tests/basic_tests.h"

namespace open_spiel {
namespace scopone_scientifico {
namespace {

constexpr char kGameName[] = "scopone_scientifico";

void BasicScoponeTests() {
  testing::LoadGameTest(kGameName);
  testing::ChanceOutcomesTest(*LoadGame(kGameName));
  testing::RandomSimTest(*LoadGame(kGameName), 100);
  testing::ResampleInfostateTest(*LoadGame(kGameName), 10);
}

// Deals the given hands: card k of the deal goes to player k % 4.
std::unique_ptr<State> Deal(const std::array<std::vector<int>, 4>& hands) {
  std::unique_ptr<State> state = LoadGame(kGameName)->NewInitialState();
  for (int i = 0; i < kHandSize; ++i) {
    for (Player p = 0; p < kNumPlayers; ++p) state->ApplyAction(hands[p][i]);
  }
  SPIEL_CHECK_EQ(state->CurrentPlayer(), 0);
  return state;
}

// Each player holds one whole suit: P0 Bastoni, P1 Coppe, P2 Denari, P3 Spade.
std::unique_ptr<State> DealBySuit() {
  std::array<std::vector<int>, 4> hands;
  for (Player p = 0; p < kNumPlayers; ++p) {
    for (int rank = 1; rank <= kNumRanks; ++rank) {
      hands[p].push_back(MakeCard(p, rank));
    }
  }
  return Deal(hands);
}

const ScoponeState& AsScopone(const State& state) {
  return static_cast<const ScoponeState&>(state);
}

void CardEncodingTest() {
  SPIEL_CHECK_EQ(CardString(MakeCard(kBastoni, 1)), "AB");
  SPIEL_CHECK_EQ(CardString(MakeCard(kDenari, 7)), "7D");
  SPIEL_CHECK_EQ(CardString(MakeCard(kCoppe, 9)), "CC");
  SPIEL_CHECK_EQ(CardString(MakeCard(kSpade, 10)), "RS");
  SPIEL_CHECK_EQ(CardRank(MakeCard(kSpade, 8)), 8);
  SPIEL_CHECK_EQ(CardSuit(MakeCard(kSpade, 8)), kSpade);
}

// Builds the table 4B 3C 2D AS: no card can be taken while it is built.
std::unique_ptr<State> TableOneToFour() {
  std::unique_ptr<State> state = DealBySuit();
  state->ApplyAction(MakeCard(kBastoni, 4));  // P0
  state->ApplyAction(MakeCard(kCoppe, 3));    // P1
  state->ApplyAction(MakeCard(kDenari, 2));   // P2
  state->ApplyAction(MakeCard(kSpade, 1));    // P3
  const std::vector<int> want = {MakeCard(kBastoni, 4), MakeCard(kCoppe, 3),
                                 MakeCard(kDenari, 2), MakeCard(kSpade, 1)};
  SPIEL_CHECK_EQ(AsScopone(*state).Table(), want);
  SPIEL_CHECK_EQ(state->CurrentPlayer(), 0);
  return state;
}

// A card of the same rank must be taken alone, even when a sum is possible.
void MatchBeatsSumTest() {
  std::unique_ptr<State> state = TableOneToFour();
  state->ApplyAction(MakeCard(kBastoni, 3));  // 3 = 3C, but also 2D + AS
  const ScoponeState& s = AsScopone(*state);
  SPIEL_CHECK_EQ(s.PendingCard(), -1);
  SPIEL_CHECK_EQ(s.Plays().back().taken,
                 std::vector<int>{MakeCard(kCoppe, 3)});
  SPIEL_CHECK_EQ(s.Table().size(), 3);
  SPIEL_CHECK_EQ(state->CurrentPlayer(), 1);
}

// 6 can take 4B + 2D or 3C + 2D + AS: the player chooses.
void ChooseCaptureTest() {
  std::unique_ptr<State> state = TableOneToFour();
  state->ApplyAction(MakeCard(kBastoni, 6));
  SPIEL_CHECK_EQ(state->CurrentPlayer(), 0);
  const std::vector<Action> want = {kFirstTakeAction + MakeCard(kBastoni, 4),
                                    kFirstTakeAction + MakeCard(kCoppe, 3)};
  SPIEL_CHECK_EQ(state->LegalActions(), want);
  state->ApplyAction(kFirstTakeAction + MakeCard(kCoppe, 3));
  const ScoponeState& s = AsScopone(*state);
  SPIEL_CHECK_EQ(s.PendingCard(), -1);
  const std::vector<int> taken = {MakeCard(kCoppe, 3), MakeCard(kDenari, 2),
                                  MakeCard(kSpade, 1)};
  SPIEL_CHECK_EQ(s.Plays().back().taken, taken);
  SPIEL_CHECK_EQ(s.Table(), std::vector<int>{MakeCard(kBastoni, 4)});
  SPIEL_CHECK_FALSE(s.Plays().back().scopa);
  SPIEL_CHECK_EQ(s.PileOf(MakeCard(kBastoni, 6)), 0);
  SPIEL_CHECK_EQ(s.PileOf(MakeCard(kSpade, 1)), 0);
  SPIEL_CHECK_EQ(state->CurrentPlayer(), 1);
}

// 7 can take 4B + 3C or 4B + 2D + AS: 4B is chosen automatically, then the
// player chooses. The next player then takes the last card with a scopa.
void ForcedPrefixAndScopaTest() {
  std::unique_ptr<State> state = TableOneToFour();
  state->ApplyAction(MakeCard(kBastoni, 7));
  const ScoponeState& s = AsScopone(*state);
  SPIEL_CHECK_EQ(s.Chosen(), std::vector<int>{MakeCard(kBastoni, 4)});
  const std::vector<Action> want = {kFirstTakeAction + MakeCard(kCoppe, 3),
                                    kFirstTakeAction + MakeCard(kDenari, 2)};
  SPIEL_CHECK_EQ(state->LegalActions(), want);
  state->ApplyAction(kFirstTakeAction + MakeCard(kDenari, 2));
  SPIEL_CHECK_EQ(s.Table(), std::vector<int>{MakeCard(kCoppe, 3)});
  SPIEL_CHECK_EQ(state->CurrentPlayer(), 1);
  // P1 plays AC: no match, no sum, it stays on the table.
  state->ApplyAction(MakeCard(kCoppe, 1));
  SPIEL_CHECK_EQ(s.Table().size(), 2);
  // P2 plays 4D: AC + 3C = 4, the whole table: scopa for pair 0.
  state->ApplyAction(MakeCard(kDenari, 4));
  SPIEL_CHECK_TRUE(s.Table().empty());
  SPIEL_CHECK_TRUE(s.Plays().back().scopa);
  SPIEL_CHECK_EQ(s.Scope(0), 1);
  SPIEL_CHECK_EQ(s.Scope(1), 0);
}

// Recomputes the points of a finished hand independently from the piles.
std::array<double, 2> RecomputePoints(const ScoponeState& s) {
  std::array<double, 2> points{};
  std::array<int, 2> cards{}, denari{};
  std::array<double, 2> primiera{};
  for (int team = 0; team < 2; ++team) {
    for (int suit = 0; suit < kNumSuits; ++suit) {
      double best = 0;
      for (int rank = 1; rank <= 7; ++rank) {
        if (s.PileOf(MakeCard(suit, rank)) != team) continue;
        best = std::max(best, rank == 1 ? 5.5 : static_cast<double>(rank));
      }
      primiera[team] += best;
    }
    for (int card = 0; card < kNumCards; ++card) {
      if (s.PileOf(card) != team) continue;
      ++cards[team];
      if (CardSuit(card) == kDenari) ++denari[team];
    }
    points[team] += s.Scope(team);
    if (s.PileOf(MakeCard(kDenari, 7)) == team) points[team] += 1;
    int run = 0;
    while (run < 10 && s.PileOf(MakeCard(kDenari, run + 1)) == team) ++run;
    if (run >= 3) points[team] += run;
  }
  for (int team = 0; team < 2; ++team) {
    if (cards[team] > cards[1 - team]) points[team] += 1;
    if (denari[team] > denari[1 - team]) points[team] += 1;
    if (primiera[team] > primiera[1 - team]) points[team] += 1;
  }
  return points;
}

void RandomGamesScoringTest() {
  std::shared_ptr<const Game> game = LoadGame(kGameName);
  std::mt19937 rng(1234);
  for (int i = 0; i < 300; ++i) {
    std::unique_ptr<State> state = game->NewInitialState();
    while (!state->IsTerminal()) {
      std::vector<Action> actions = state->LegalActions();
      std::uniform_int_distribution<int> dis(0, actions.size() - 1);
      state->ApplyAction(actions[dis(rng)]);
    }
    const ScoponeState& s = AsScopone(*state);
    int in_piles = 0;
    for (int card = 0; card < kNumCards; ++card) {
      SPIEL_CHECK_GE(s.PileOf(card), 0);
      ++in_piles;
    }
    SPIEL_CHECK_EQ(in_piles, kNumCards);
    SPIEL_CHECK_TRUE(s.Table().empty());
    SPIEL_CHECK_EQ(s.Plays().size(), kNumCards);
    SPIEL_CHECK_FALSE(s.Plays().back().scopa);
    const std::array<double, 2> points = RecomputePoints(s);
    SPIEL_CHECK_EQ(s.Scores()[0].Total(), points[0]);
    SPIEL_CHECK_EQ(s.Scores()[1].Total(), points[1]);
    const std::vector<double> returns = state->Returns();
    SPIEL_CHECK_EQ(returns[0], points[0] - points[1]);
    SPIEL_CHECK_EQ(returns[2], returns[0]);
    SPIEL_CHECK_EQ(returns[1], -returns[0]);
    SPIEL_CHECK_EQ(returns[3], -returns[0]);
    SPIEL_CHECK_LE(returns[0], game->MaxUtility());
    SPIEL_CHECK_GE(returns[0], game->MinUtility());
  }
}

// One suit per player, everyone plays its lowest card: P1 and P3 take every
// card by matching rank, each take is a scopa except the very last one. This
// is the highest possible score of a pair.
void AllCardsToOnePairTest() {
  std::unique_ptr<State> state = DealBySuit();
  while (!state->IsTerminal()) state->ApplyAction(state->LegalActions()[0]);
  const ScoponeState& s = AsScopone(*state);
  SPIEL_CHECK_FALSE(s.Plays().back().scopa);
  const TeamScore& a = s.Scores()[0];
  const TeamScore& b = s.Scores()[1];
  SPIEL_CHECK_EQ(a.Total(), 0);
  SPIEL_CHECK_EQ(b.scope, 19);
  SPIEL_CHECK_EQ(b.settebello, 1);
  SPIEL_CHECK_EQ(b.carte, 1);
  SPIEL_CHECK_EQ(b.num_cards, 40);
  SPIEL_CHECK_EQ(b.denari, 1);
  SPIEL_CHECK_EQ(b.num_denari, 10);
  SPIEL_CHECK_EQ(b.primiera, 1);
  SPIEL_CHECK_EQ(b.primiera_halves, 56);  // 4 sevens
  SPIEL_CHECK_EQ(b.napoli, 10);
  SPIEL_CHECK_EQ(b.Total(), 33);
  SPIEL_CHECK_EQ(state->Returns()[1], LoadGame(kGameName)->MaxUtility());
}

}  // namespace
}  // namespace scopone_scientifico
}  // namespace open_spiel

int main(int argc, char** argv) {
  open_spiel::scopone_scientifico::CardEncodingTest();
  open_spiel::scopone_scientifico::BasicScoponeTests();
  open_spiel::scopone_scientifico::MatchBeatsSumTest();
  open_spiel::scopone_scientifico::ChooseCaptureTest();
  open_spiel::scopone_scientifico::ForcedPrefixAndScopaTest();
  open_spiel::scopone_scientifico::RandomGamesScoringTest();
  open_spiel::scopone_scientifico::AllCardsToOnePairTest();
}
