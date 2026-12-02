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

import {act} from 'react';
import {afterEach, describe, expect, it, vi} from 'vitest';

import type {Frame, Presentation} from '../../contract/contract.ts';
import {RENDERERS} from '../../renderers/registry.ts';
import {frame} from '../../testing/frames.ts';
import {type Rendered, button, only, render} from '../../testing/render.tsx';
import {ScoponeRenderer} from './scopone_renderer.tsx';
import {clientCode} from './scopone_view.ts';

let rendered: Rendered | null = null;

afterEach(() => {
  rendered?.unmount();
  rendered = null;
});

const HIDDEN = Array.from({length: 9}, () => null);

// Seat 0 to play onto 4B 3C 2D AS, as the adapter writes it.
function playView(
  seat0: ReadonlyArray<string | null>,
): Record<string, unknown> {
  return {
    seats: [
      {seat: 0, team: 0, cards: seat0},
      {seat: 1, team: 1, cards: HIDDEN},
      {seat: 2, team: 0, cards: HIDDEN},
      {seat: 3, team: 1, cards: HIDDEN},
    ],
    dealer: 3,
    phase: 'play',
    table: ['4B', '3C', '2D', 'AS'],
    piles: [
      {team: 0, cards: [], scope: 0},
      {team: 1, cards: [], scope: 0},
    ],
    capture: null,
    lastPlay: {seat: 3, card: 'AS', taken: [], scopa: false},
    leftover: null,
    score: null,
    toMove: 0,
  };
}

function presentation(
  view: unknown,
  actions: Presentation['actions'] = [],
): Presentation {
  return {renderer: 'scopone_scientifico', view, actions};
}

function seatFrame(seat: number, shown: Presentation): Frame {
  return frame({
    viewer: {kind: 'seat', seat},
    omniscient: false,
    presentation: shown,
  });
}

// The end of a hand: pair 1 won by 4 after a scopa.
function terminalView(): Record<string, unknown> {
  return {
    ...playView([]),
    phase: 'terminal',
    toMove: null,
    table: [],
    lastPlay: {seat: 1, card: 'AC', taken: ['AB'], scopa: true},
    leftover: {team: 1, cards: ['FD']},
    score: [
      {
        team: 0,
        scope: 0,
        settebello: 1,
        carte: 0,
        denari: 0,
        primiera: 1,
        napoli: 0,
        total: 2,
        numCards: 19,
        numDenari: 4,
        primieraSum: 26,
      },
      {
        team: 1,
        scope: 1,
        settebello: 0,
        carte: 1,
        denari: 1,
        primiera: 0,
        napoli: 3,
        total: 6,
        numCards: 21,
        numDenari: 6,
        primieraSum: 25.5,
      },
    ],
  };
}

describe('clientCode', () => {
  it('maps Italian cards onto the French codes the card faces draw', () => {
    expect(clientCode('7D')).toBe('7d');
    expect(clientCode('AB')).toBe('Ac');
    expect(clientCode('FC')).toBe('Jh');
    expect(clientCode('CC')).toBe('Qh');
    expect(clientCode('RS')).toBe('Ks');
    expect(() => clientCode('9D')).toThrow();
  });
});

describe('ScoponeRenderer', () => {
  it('is registered as a board', () => {
    expect(RENDERERS.get('scopone_scientifico')).toBe(ScoponeRenderer);
  });

  it('plays a card from the hand', () => {
    const shown = presentation(playView(['6B', '7D']), [
      {id: 5, hint: {card: '6B'}},
      {id: 26, hint: {card: '7D'}},
    ]);
    const play = vi.fn();
    rendered = render(
      <ScoponeRenderer
        frame={seatFrame(0, shown)}
        presentation={shown}
        play={play}
      />,
    );
    const {container} = rendered;
    expect(container.textContent).toContain('Player 0 to play');
    expect(container.textContent).toContain('Player 3 (dealer)');
    expect(container.textContent).toContain('Player 3 left Asso di Spade');
    act(() => {
      only(container, 'button[aria-label="7 di Denari: play"]').click();
    });
    expect(play).toHaveBeenCalledWith(26);
    // Table cards are not buttons while a card is to be played.
    const table = only(container, 'section[aria-label="On the table"]');
    expect(table.querySelectorAll('button')).toHaveLength(0);
  });

  it('takes a table card while choosing a capture', () => {
    const view = {
      ...playView(['7D']),
      phase: 'capture',
      capture: {seat: 0, card: '6B', chosen: []},
    };
    const shown = presentation(view, [
      {id: 43, hint: {take: '4B', label: 'Take 4 di Bastoni, 2 di Denari'}},
      {
        id: 52,
        hint: {
          take: '3C',
          label: 'Take 3 di Coppe, 2 di Denari, Asso di Spade',
        },
      },
    ]);
    const play = vi.fn();
    rendered = render(
      <ScoponeRenderer
        frame={seatFrame(0, shown)}
        presentation={shown}
        play={play}
      />,
    );
    const {container} = rendered;
    expect(container.textContent).toContain(
      'Player 0 chooses what 6 di Bastoni takes',
    );
    act(() => {
      only(container, 'button[aria-label="3 di Coppe: play"]').click();
    });
    expect(play).toHaveBeenCalledWith(52);
    act(() => {
      button('Take 4 di Bastoni, 2 di Denari', container).click();
    });
    expect(play).toHaveBeenCalledWith(43);
  });
});

describe('ScoponeRenderer layout and end', () => {
  it('draws the viewer at the bottom and the next seat on the right', () => {
    const shown = presentation(playView(HIDDEN));
    rendered = render(
      <ScoponeRenderer
        frame={seatFrame(2, shown)}
        presentation={shown}
        play={null}
      />,
    );
    const {container} = rendered;
    const placeOf = (label: string): string | null =>
      only(container, `section[aria-label^="${label}"]`)
        .closest('.scopone-seat')
        ?.getAttribute('data-place') ?? null;
    expect(placeOf('Player 2')).toBe('bottom');
    expect(placeOf('Player 3')).toBe('right');
    expect(placeOf('Player 0')).toBe('top');
    expect(placeOf('Player 1')).toBe('left');
  });

  it('shows a scopa and the final score', () => {
    const view = terminalView();
    const shown = presentation(view);
    rendered = render(
      <ScoponeRenderer
        frame={frame({presentation: shown, returns: [-4, 4, -4, 4]})}
        presentation={shown}
        play={null}
      />,
    );
    const {container} = rendered;
    expect(container.textContent).toContain('P1 + P3 win by 4');
    expect(container.textContent).toContain(
      'Player 1: Asso di Coppe takes Asso di Bastoni — Scopa!',
    );
    expect(container.textContent).toContain(
      'Left on the table to P1 + P3: Fante di Denari',
    );
    const score = only(container, 'table[aria-label="Score"]');
    expect(score.textContent).toContain('Primiera1 (26)0 (25.5)');
    expect(score.textContent).toContain('Total26');
  });
});
