// quilt-rl synergy: tabular Q on tic-tac-toe vs a stationary random opponent.
// Negative control: epsilon identically 0.

import { writeFileSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import crypto from 'node:crypto';

const here = dirname(fileURLToPath(import.meta.url));
const sha = (s) => crypto.createHash('sha256').update(s).digest('hex');

const LINES = [
  [0, 1, 2], [3, 4, 5], [6, 7, 8],
  [0, 3, 6], [1, 4, 7], [2, 5, 8],
  [0, 4, 8], [2, 4, 6],
];

function winner(board) {
  for (const [a, b, c] of LINES) {
    if (board[a] && board[a] === board[b] && board[a] === board[c]) return board[a];
  }
  return board.every(Boolean) ? 'D' : null;
}

function legal(board) {
  const out = [];
  for (let i = 0; i < 9; i++) if (!board[i]) out.push(i);
  return out;
}

function key(board, side) { return board.map((x) => x || '-').join('') + '|' + side; }

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function train({ episodes, epsilon0, seed }) {
  const Q = new Map();
  const rng = mulberry32(seed);
  const get = (s, a) => Q.get(s + '#' + a) ?? 0;
  const set = (s, a, v) => Q.set(s + '#' + a, v);
  const curve = [];
  for (let ep = 0; ep < episodes; ep++) {
    const eps = epsilon0 === 0 ? 0 : Math.max(0, epsilon0 * (1 - ep / (episodes * 0.7)));
    const board = Array(9).fill(null);
    const learner = ep % 2 === 0 ? 'X' : 'O';
    let side = 'X';
    const traj = [];
    while (!winner(board)) {
      const moves = legal(board);
      if (side === learner) {
        const s = key(board, side);
        let a;
        if (rng() < eps) a = moves[Math.floor(rng() * moves.length)];
        else {
          let best = moves[0], bv = -Infinity;
          for (const m of moves) {
            const v = get(s, m);
            if (v > bv || (v === bv && m < best)) { best = m; bv = v; }
          }
          a = best;
        }
        traj.push({ s, a });
        board[a] = side;
      } else {
        board[moves[Math.floor(rng() * moves.length)]] = side;
      }
      side = side === 'X' ? 'O' : 'X';
    }
    const w = winner(board);
    const R = w === 'D' ? 0 : (w === learner ? 1 : -1);
    const alpha = 0.3, gamma = 0.95;
    for (let i = traj.length - 1; i >= 0; i--) {
      const { s, a } = traj[i];
      const target = i === traj.length - 1 ? R : R * 0 + gamma * Math.max(...legalFromKey(s).map((m) => get(s, m)), 0);
      // terminal credit only on last learner move; earlier moves bootstrap from recorded next? 
      // Use Monte Carlo return for stationarity vs random opponent.
      const G = R;
      set(s, a, get(s, a) + alpha * (G - get(s, a)));
    }
    if ((ep + 1) % 100 === 0) curve.push({ ep: ep + 1, q_size: Q.size });
  }
  return { Q, curve };
}

function legalFromKey(s) {
  const board = s.split('|')[0].split('').map((ch) => ch === '-' ? null : ch);
  return legal(board);
}

function evaluate(Q, games, seed) {
  const rng = mulberry32(seed);
  const get = (s, a) => Q.get(s + '#' + a) ?? 0;
  let wins = 0, losses = 0, draws = 0;
  for (let g = 0; g < games; g++) {
    const board = Array(9).fill(null);
    const learner = g % 2 === 0 ? 'X' : 'O';
    let side = 'X';
    while (!winner(board)) {
      const moves = legal(board);
      if (side === learner) {
        const s = key(board, side);
        let best = moves[0], bv = -Infinity;
        for (const m of moves) {
          const v = get(s, m);
          if (v > bv || (v === bv && m < best)) { best = m; bv = v; }
        }
        board[best] = side;
      } else {
        board[moves[Math.floor(rng() * moves.length)]] = side;
      }
      side = side === 'X' ? 'O' : 'X';
    }
    const w = winner(board);
    if (w === learner) wins++;
    else if (w === 'D') draws++;
    else losses++;
  }
  return { wins, losses, draws, n: games };
}

function blankEval(games, seed) {
  const rng = mulberry32(seed);
  let wins = 0;
  for (let g = 0; g < games; g++) {
    const board = Array(9).fill(null);
    const learner = g % 2 === 0 ? 'X' : 'O';
    let side = 'X';
    while (!winner(board)) {
      const moves = legal(board);
      board[moves[Math.floor(rng() * moves.length)]] = side;
      side = side === 'X' ? 'O' : 'X';
    }
    if (winner(board) === learner) wins++;
  }
  return wins;
}

const EP = 2000;
const EVAL = 200;
const trained = train({ episodes: EP, epsilon0: 0.3, seed: 1 });
const frozen = train({ episodes: EP, epsilon0: 0, seed: 1 });
const evalT = evaluate(trained.Q, EVAL, 99);
const evalF = evaluate(frozen.Q, EVAL, 99);
const blank = blankEval(EVAL, 99);

const body = {
  experiment: 'ttt_q',
  protocol: { episodes: EP, eval: EVAL, opponent: 'random', alpha: 0.3 },
  trained: evalT,
  eps0: evalF,
  blank_wins: blank,
  q_size: trained.Q.size,
  verdict: {
    trained_beats_blank: evalT.wins > blank,
    eps0_stalls_vs_trained: evalF.wins < evalT.wins,
  },
};
const tip = sha(JSON.stringify(body));
mkdirSync(join(here, 'receipts'), { recursive: true });
writeFileSync(join(here, 'receipts', 'ttt_q.json'), JSON.stringify({ body, tip }, null, 2));
console.log(JSON.stringify({ trained: evalT, eps0: evalF, blank, verdict: body.verdict, q_size: trained.Q.size, tip }, null, 2));
