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

// The scopone_scientifico view as the server's adapter sends it
// (scopone_scientifico_adapter.py), read with the checked struct readers, and
// the skin its cards are drawn with.
//
// The adapter names cards by the game's codes: the rank (A, 2..7, F Fante,
// C Cavallo, R Re) then the suit (B Bastoni, C Coppe, D Denari, S Spade).
// The shared card components draw French codes, so the reader turns each
// card into one: Bastoni, Coppe, Denari and Spade travel as clubs, hearts,
// diamonds and spades, and Fante, Cavallo and Re as J, Q and K. The skin
// draws them back as Italian cards.

import type {Card, Rank, Suit} from '../../cards/card.ts';
import type {Skin, SuitTone} from '../../cards/skins.ts';
import type {Presentation} from '../../contract/contract.ts';
import {readHints} from '../../renderers/hints.ts';
import {
  array,
  boolean,
  field,
  integer,
  nullable,
  number,
  record,
  string,
} from '../../renderers/struct_reader.ts';

/** One seat: its pair and its hand, null for each hidden card. */
export interface ScoponeSeat {
  readonly seat: number;
  readonly team: number;
  readonly cards: ReadonlyArray<string | null>;
}

/** The cards a pair has taken and its scope. */
export interface ScoponePile {
  readonly team: number;
  readonly cards: readonly string[];
  readonly scope: number;
}

/** A capture being chosen: the card played and the cards chosen so far. */
export interface ScoponeCapture {
  readonly seat: number;
  readonly card: string;
  readonly chosen: readonly string[];
}

/** A finished play: the card, what it took and whether it was a scopa. */
export interface ScoponePlay {
  readonly seat: number;
  readonly card: string;
  readonly taken: readonly string[];
  readonly scopa: boolean;
}

/** One pair's points at the end of the hand. */
export interface ScoponeScore {
  readonly team: number;
  readonly scope: number;
  readonly settebello: number;
  readonly carte: number;
  readonly denari: number;
  readonly primiera: number;
  readonly napoli: number;
  readonly total: number;
  readonly numCards: number;
  readonly numDenari: number;
  readonly primieraSum: number;
}

/** The stage of the hand. */
export type ScoponePhase = 'deal' | 'play' | 'capture' | 'terminal';

/** The whole table, as one viewer may see it; cards are French codes. */
export interface ScoponeView {
  readonly seats: readonly ScoponeSeat[];
  readonly dealer: number;
  readonly phase: ScoponePhase;
  readonly table: readonly string[];
  readonly piles: readonly ScoponePile[];
  readonly capture: ScoponeCapture | null;
  readonly lastPlay: ScoponePlay | null;
  readonly leftover: {
    readonly team: number;
    readonly cards: readonly string[];
  } | null;
  readonly score: readonly ScoponeScore[] | null;
  readonly toMove: number | null;
}

const PHASES: readonly ScoponePhase[] = ['deal', 'play', 'capture', 'terminal'];

const RANK_TO_CLIENT: Readonly<Record<string, Rank>> = {
  A: 'A',
  '2': '2',
  '3': '3',
  '4': '4',
  '5': '5',
  '6': '6',
  '7': '7',
  F: 'J',
  C: 'Q',
  R: 'K',
};

const SUIT_TO_CLIENT: Readonly<Record<string, Suit>> = {
  B: 'c',
  C: 'h',
  D: 'd',
  S: 's',
};

/**
 * The French code the card components draw for the game's card code:
 * "7D" (7 di Denari) is "7d", "CC" (Cavallo di Coppe) is "Qh".
 */
export function clientCode(code: string): string {
  const rank = code.length === 2 ? RANK_TO_CLIENT[code.charAt(0)] : undefined;
  const suit = code.length === 2 ? SUIT_TO_CLIENT[code.charAt(1)] : undefined;
  if (rank === undefined || suit === undefined) {
    throw new Error(`"${code}" is not a scopone card.`);
  }
  return `${rank}${suit}`;
}

function readPhase(value: unknown, path: string): ScoponePhase {
  const text = string(value, path);
  const phase = PHASES.find(candidate => candidate === text);
  if (phase === undefined) throw new Error(`${path}: unknown phase ${text}.`);
  return phase;
}

function readCard(value: unknown, path: string): string {
  return clientCode(string(value, path));
}

function readCards(value: unknown, path: string): string[] {
  return array(value, path, readCard);
}

function readSeat(value: unknown, path: string): ScoponeSeat {
  return {
    seat: field(value, path, 'seat', integer),
    team: field(value, path, 'team', integer),
    cards: field(value, path, 'cards', (cards, cardsPath) =>
      array(cards, cardsPath, (card, cardPath) =>
        nullable(card, cardPath, readCard),
      ),
    ),
  };
}

function readPile(value: unknown, path: string): ScoponePile {
  return {
    team: field(value, path, 'team', integer),
    cards: field(value, path, 'cards', readCards),
    scope: field(value, path, 'scope', integer),
  };
}

function readScore(value: unknown, path: string): ScoponeScore {
  return {
    team: field(value, path, 'team', integer),
    scope: field(value, path, 'scope', integer),
    settebello: field(value, path, 'settebello', integer),
    carte: field(value, path, 'carte', integer),
    denari: field(value, path, 'denari', integer),
    primiera: field(value, path, 'primiera', integer),
    napoli: field(value, path, 'napoli', integer),
    total: field(value, path, 'total', integer),
    numCards: field(value, path, 'numCards', integer),
    numDenari: field(value, path, 'numDenari', integer),
    primieraSum: field(value, path, 'primieraSum', number),
  };
}

/** The scopone view of a presentation; throws naming a malformed field. */
export function readScoponeView(view: unknown): ScoponeView {
  const path = 'view';
  return {
    seats: field(view, path, 'seats', (value, seatsPath) =>
      array(value, seatsPath, readSeat),
    ),
    dealer: field(view, path, 'dealer', integer),
    phase: field(view, path, 'phase', readPhase),
    table: field(view, path, 'table', readCards),
    piles: field(view, path, 'piles', (value, pilesPath) =>
      array(value, pilesPath, readPile),
    ),
    capture: field(view, path, 'capture', (value, capturePath) =>
      nullable(value, capturePath, (c, p) => ({
        seat: field(c, p, 'seat', integer),
        card: field(c, p, 'card', readCard),
        chosen: field(c, p, 'chosen', readCards),
      })),
    ),
    lastPlay: field(view, path, 'lastPlay', (value, playPath) =>
      nullable(value, playPath, (play, p) => ({
        seat: field(play, p, 'seat', integer),
        card: field(play, p, 'card', readCard),
        taken: field(play, p, 'taken', readCards),
        scopa: field(play, p, 'scopa', boolean),
      })),
    ),
    leftover: field(view, path, 'leftover', (value, leftPath) =>
      nullable(value, leftPath, (left, p) => ({
        team: field(left, p, 'team', integer),
        cards: field(left, p, 'cards', readCards),
      })),
    ),
    score: field(view, path, 'score', (value, scorePath) =>
      nullable(value, scorePath, (scores, p) => array(scores, p, readScore)),
    ),
    toMove: field(view, path, 'toMove', (value, movePath) =>
      nullable(value, movePath, integer),
    ),
  };
}

/** The actions of the hints, by the French code of the card they name. */
export interface ScoponeActions {
  /** A hand card to play. */
  readonly play: ReadonlyMap<string, number>;
  /** A table card to take while a capture is chosen. */
  readonly take: ReadonlyMap<string, number>;
  /** The label of each take: what choosing that card takes. */
  readonly takeLabels: ReadonlyMap<number, string>;
}

/** The play and take actions hinted in `presentation`. */
export function scoponeActions(presentation: Presentation): ScoponeActions {
  const play = new Map<string, number>();
  const take = new Map<string, number>();
  const takeLabels = new Map<number, string>();
  const hinted = readHints(presentation, (hint, path) => {
    if (hint === null) return null;
    const fields = record(hint, path);
    if ('card' in fields) {
      return {
        kind: 'play',
        code: field(hint, path, 'card', readCard),
        label: '',
      };
    }
    if ('take' in fields) {
      return {
        kind: 'take',
        code: field(hint, path, 'take', readCard),
        label: field(hint, path, 'label', string),
      };
    }
    return null;
  });
  for (const {action, hint} of hinted) {
    if (hint.kind === 'play') {
      play.set(hint.code, action);
    } else {
      take.set(hint.code, action);
      takeLabels.set(action, hint.label);
    }
  }
  return {play, take, takeLabels};
}

const SUIT_NAMES: Record<Suit, string> = {
  c: 'Bastoni',
  h: 'Coppe',
  d: 'Denari',
  s: 'Spade',
};

const GLYPHS: Record<Suit, string> = {
  c: '🪵',
  h: '🏆',
  d: '🪙',
  s: '🗡️',
};

const RANK_LABELS: Partial<Record<Rank, string>> = {
  J: 'F',
  Q: 'C',
  K: 'R',
};

const RANK_NAMES: Partial<Record<Rank, string>> = {
  A: 'Asso',
  J: 'Fante',
  Q: 'Cavallo',
  K: 'Re',
};

/** The Italian name of a suit: "Denari". */
export function suitName(suit: Suit): string {
  return SUIT_NAMES[suit];
}

/** The Italian name of a card: "7 di Denari", "Asso di Bastoni". */
export function cardName({rank, suit}: Card): string {
  return `${RANK_NAMES[rank] ?? rank} di ${SUIT_NAMES[suit]}`;
}

const TONES: Record<Suit, SuitTone> = {
  c: 'green',
  h: 'red',
  d: 'black',
  s: 'blue',
};

/** The scopone skin: Italian suits, and F, C and R for the pictures. */
export const SCOPONE_SKIN: Skin = scoponeSkin();

function scoponeSkin(): Skin {
  return {
    name: 'scopone_scientifico',
    rankLabel: rank => RANK_LABELS[rank] ?? rank,
    suitGlyph: suit => GLYPHS[suit],
    suitTone: suit => TONES[suit],
    cardName,
  };
}
