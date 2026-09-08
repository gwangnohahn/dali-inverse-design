# Revision experiment results (Digital Discovery revision)

Seed-level raw results (CSV) for every experiment added in the revision.
Folder names are internal run labels; they map to the paper as follows.

| Folder | Paper location | Content |
|---|---|---|
| `track_A/` | SI Section 7.3, Fig. S12 | Five standard test functions × seven methods (350 runs) |
| `track_B/` | SI Section 7.3, Fig. S13–S14 | 3×3 sparsity–coverage Gaussian-mixture family (450 runs) |
| `track_B_LE/` | SI Section 7.4, Fig. S15 | Local-exploitation (LE) diagnostic and LE-only control (220 runs) |
| `track_C/` | Main Section 3.11, Fig. 10 | Two constrained problems, all methods (100 runs) |
| `track_C_LE/`, `track_C_warm{20,50,100}/`, `track_C_LE_warm{20,50,100}/` | SI Section 7.5, Fig. S16 | Warm-start size sensitivity, DALI and DALI+LE (120 runs) |
| `track_D/` | SI Section 7.6, Table S4 | DTLZ2 (M = 3, D = 6) multi-objective check (30 runs) |
| `v2_logx/` | SI Section 8, Fig. S17 | Proposal-coordinate logging on the three emulator datasets |
| `pilot/` | — | Small pilot runs used to validate the pipeline (not reported) |
| `stats/` | — | Aggregated statistics used to draw the revision figures (`revision_fig_stats.json`, `density_stats.json`) |

`*_proposals.csv` files contain every proposal's coordinates; the matching CSVs
without the suffix contain per-cycle objective values. All experiments use ten
seeds (43, 77, 777, 34, 1004, 0, 1, 2, 3, 7) and the protocol of the main paper
(warm start 200 unless stated, 20 cycles × batch 5).
