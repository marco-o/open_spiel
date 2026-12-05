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

// The scopone_scientifico renderer: a four-seat table, the viewer at the
// bottom and its partner across, play running counterclockwise (bottom,
// right, top, left), the cards on the table in the middle and both pairs'
// piles in a corner. While a capture is chosen, the table cards that can be
// taken are pressed; at the end the score is drawn as a table.

import type {JSX} from 'react';

import {parseCard} from '../../cards/card.ts';
import {CardFace} from '../../cards/card_face.tsx';
import {Hand} from '../../cards/hand.tsx';
import type {Frame} from '../../contract/contract.ts';
import {sessionModeOf, useBottomSeat} from '../../game/bottom_seat.ts';
import type {RendererEntry, RendererProps} from '../../renderers/renderer.ts';
import {
  SCOPONE_SKIN,
  type ScoponeActions,
  type ScoponeScore,
  type ScoponeView,
  cardName,
  readScoponeView,
  scoponeActions,
} from './scopone_view.ts';

import './scopone.css';

/** Where a seat sits, relative to the seat drawn at the bottom. */
type Place = 'bottom' | 'right' | 'top' | 'left';

// Counterclockwise: the next seat to play sits on the right.
const PLACES: readonly Place[] = ['bottom', 'right', 'top', 'left'];

function placeOf(seat: number, bottom: number): Place {
  return PLACES[(seat - bottom + 4) % 4] ?? 'bottom';
}

function seatName(seat: number): string {
  return `Player ${String(seat)}`;
}

function teamName(team: number): string {
  return team === 0 ? 'P0 + P2' : 'P1 + P3';
}

function names(codes: readonly string[]): string {
  return codes.map(code => cardName(parseCard(code))).join(', ');
}

function statusText(view: ScoponeView, frame: Frame): string {
  const mover = view.toMove === null ? '' : seatName(view.toMove);
  switch (view.phase) {
    case 'deal':
      return 'Dealing…';
    case 'play':
      return `${mover} to play`;
    case 'capture': {
      const card = view.capture === null ? '' : names([view.capture.card]);
      return `${mover} chooses what ${card} takes`;
    }
    case 'terminal': {
      const value = (frame.returns ?? [])[0] ?? 0;
      if (value === 0) return 'The hand is a draw';
      const winner = value > 0 ? 0 : 1;
      return `${teamName(winner)} win by ${String(Math.abs(value))}`;
    }
    default: {
      const unreachable: never = view.phase;
      throw new Error(`Unhandled phase: ${String(unreachable)}`);
    }
  }
}

/** Each pair's pile: how many cards it took and its scope. */
function InfoBox({view}: {readonly view: ScoponeView}): JSX.Element {
  return (
    <dl className="scopone-info" aria-label="Piles">
      <div className="scopone-info__item">
        <dt>Dealer</dt>
        <dd>{seatName(view.dealer)}</dd>
      </div>
      {view.piles.map(pile => (
        <div className="scopone-info__item" key={pile.team}>
          <dt>{teamName(pile.team)}</dt>
          <dd>
            {`${String(pile.cards.length)} cards · ${String(pile.scope)} ${pile.scope === 1 ? 'scopa' : 'scope'}`}
          </dd>
        </div>
      ))}
    </dl>
  );
}

/** What the last play took, said on the felt. */
function lastPlayText(view: ScoponeView): string | null {
  const play = view.lastPlay;
  if (play === null) return null;
  const card = names([play.card]);
  if (play.taken.length === 0) return `${seatName(play.seat)} left ${card}`;
  const took = `${seatName(play.seat)}: ${card} takes ${names(play.taken)}`;
  return play.scopa ? `${took} — Scopa!` : took;
}

/** The cards on the table; the ones that can be taken are buttons. */
function TableArea({
  view,
  actions,
  play,
}: {
  readonly view: ScoponeView;
  readonly actions: ScoponeActions;
  readonly play: ((action: number) => void) | null;
}): JSX.Element {
  const {capture} = view;
  const last = lastPlayText(view);
  return (
    <section className="scopone-table__middle" aria-label="Table">
      {capture !== null && (
        <div className="scopone-capture" aria-label="Capture">
          <CardFace code={capture.card} skin={SCOPONE_SKIN} />
          <p className="scopone-capture__text">
            {capture.chosen.length === 0
              ? 'Choose a card to take'
              : `Chosen: ${names(capture.chosen)}`}
          </p>
        </div>
      )}
      <Hand
        label="On the table"
        cards={view.table}
        playable={actions.take}
        play={play}
        skin={SCOPONE_SKIN}
        selected={new Set(capture?.chosen ?? [])}
      />
      {last !== null && (
        <p
          className="scopone-last"
          role="status"
          data-scopa={view.lastPlay?.scopa === true ? 'true' : undefined}
        >
          {last}
        </p>
      )}
      {view.leftover !== null && view.leftover.cards.length > 0 && (
        <p className="scopone-last">
          {`Left on the table to ${teamName(view.leftover.team)}: ${names(view.leftover.cards)}`}
        </p>
      )}
    </section>
  );
}

const SCORE_ROWS: ReadonlyArray<{
  readonly label: string;
  readonly value: (score: ScoponeScore) => string;
}> = [
  {label: 'Scope', value: s => String(s.scope)},
  {label: 'Settebello', value: s => String(s.settebello)},
  {label: 'Carte', value: s => `${String(s.carte)} (${String(s.numCards)})`},
  {label: 'Denari', value: s => `${String(s.denari)} (${String(s.numDenari)})`},
  {
    label: 'Primiera',
    value: s => `${String(s.primiera)} (${String(s.primieraSum)})`,
  },
  {label: 'Napoli', value: s => String(s.napoli)},
  {label: 'Total', value: s => String(s.total)},
];

/** The final score, a column per pair. */
function ScoreTable({
  scores,
}: {
  readonly scores: readonly ScoponeScore[];
}): JSX.Element {
  return (
    <table className="scopone-score" aria-label="Score">
      <thead>
        <tr>
          <th scope="col" />
          {scores.map(score => (
            <th scope="col" key={score.team}>
              {teamName(score.team)}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {SCORE_ROWS.map(row => (
          <tr key={row.label}>
            <th scope="row">{row.label}</th>
            {scores.map(score => (
              <td key={score.team}>{row.value(score)}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** One seat's hand at its place, marked while it is that seat's turn. */
function SeatArea({
  view,
  seat,
  bottom,
  actions,
  play,
}: {
  readonly view: ScoponeView;
  readonly seat: number;
  readonly bottom: number;
  readonly actions: ScoponeActions;
  readonly play: ((action: number) => void) | null;
}): JSX.Element {
  const entry = view.seats[seat];
  const label =
    seat === view.dealer ? `${seatName(seat)} (dealer)` : seatName(seat);
  return (
    <div
      className="scopone-seat"
      data-place={placeOf(seat, bottom)}
      data-active={view.toMove === seat ? 'true' : undefined}
    >
      <Hand
        label={label}
        cards={entry?.cards ?? []}
        playable={actions.play}
        play={play}
        skin={SCOPONE_SKIN}
        fanned={seat !== bottom}
      />
    </div>
  );
}

/** The buttons naming each capture, beside the table cards to press. */
function TakeButtons({
  actions,
  play,
}: {
  readonly actions: ScoponeActions;
  readonly play: ((action: number) => void) | null;
}): JSX.Element | null {
  if (actions.takeLabels.size === 0) return null;
  return (
    <div className="scopone-moves" role="group" aria-label="Captures">
      {[...actions.takeLabels].map(([action, label]) => (
        <button
          type="button"
          className="button"
          key={action}
          disabled={play === null}
          onClick={() => {
            play?.(action);
          }}
        >
          {label}
        </button>
      ))}
    </div>
  );
}

/** Draws a scopone scientifico frame as a four-seat card table. */
export function ScoponeRenderer({
  frame,
  presentation,
  play,
}: RendererProps): JSX.Element {
  const view = readScoponeView(presentation.view);
  const {seat: viewerSeat} = frame.viewer;
  const {seat: bottom} = useBottomSeat(
    {mode: sessionModeOf(frame.viewer)},
    {
      seat: viewerSeat,
      viewSeat: viewerSeat,
      isParticipant: viewerSeat !== null,
    },
  );
  const actions = scoponeActions(presentation);
  return (
    <div className="scopone">
      <p className="scopone-status" role="status">
        {statusText(view, frame)}
      </p>
      <div className="scopone-table">
        <InfoBox view={view} />
        {[0, 1, 2, 3].map(seat => (
          <SeatArea
            key={seat}
            view={view}
            seat={seat}
            bottom={bottom}
            actions={actions}
            play={play}
          />
        ))}
        <TableArea view={view} actions={actions} play={play} />
      </div>
      <TakeButtons actions={actions} play={play} />
      {view.score !== null && <ScoreTable scores={view.score} />}
    </div>
  );
}

/** The scopone_scientifico renderer's registry entry. */
export const SCOPONE_SCIENTIFICO_RENDERER: RendererEntry = {
  name: 'scopone_scientifico',
  render: ScoponeRenderer,
};
