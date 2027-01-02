# quilt-rl tic-tac-toe Q findings

Tabular Monte Carlo Q vs a random opponent, 2000 episodes, 200 held-out games.

| policy | wins / 200 |
|---|---|
| trained, ε annealed from 0.3 | 160 |
| ε ≡ 0 | 156 |
| blank random | 90 |

Trained beat blank. The ε ≡ 0 control did not stall: 156 vs 160. Tic-tac-toe vs random is easy enough that greedy play from Q=0 ties still learns. quilt-rl's gridworld NC1 stall does not transfer to this game.
