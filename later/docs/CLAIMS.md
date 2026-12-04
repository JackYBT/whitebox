# Confirmed engine comparisons

All clocks are seconds + seconds per move. Every experiment uses colour-paired openings, Threads=1, Hash=16 MiB and NNUE disabled. Elo intervals use paired opening outcomes.

| Component | Match archive | Challenger / opponent | Clock | Games | W / D / L | Elo [95% interval] |
|---|---|---|---|---:|---|---|
| F | [C1](../evidence/F/games/C1) | p_w8_70_ac / t_3254 | 10+0.1 | 8,000 | 2708 / 4143 / 1149 | +68.58 [+63.93, +73.26] |
| F | [C1L](../evidence/F/games/C1L) | p_w8_70_ac / t_3254 | 60+0.6 | 1,000 | 290 / 613 / 97 | +67.91 [+56.59, +79.37] |
| F | [C2](../evidence/F/games/C2) | p_w8_70_ac / w10 | 10+0.1 | 8,000 | 1647 / 5114 / 1239 | +17.73 [+13.85, +21.62] |
| F | [C2L](../evidence/F/games/C2L) | p_w8_70_ac / w10 | 60+0.6 | 1,000 | 151 / 731 / 118 | +11.47 [+2.50, +20.45] |
| pairs | [C1_10](../evidence/pairs/games/C1_10) | p2_t_sc2d_70 / t_3254 | 10+0.1 | 8,000 | 2049 / 4788 / 1163 | +38.64 [+34.41, +42.87] |
| pairs | [C1_60](../evidence/pairs/games/C1_60) | p2_t_sc2d_70 / t_3254 | 60+0.6 | 1,000 | 185 / 714 / 101 | +29.25 [+19.52, +39.03] |
| pairs | [C2_10](../evidence/pairs/games/C2_10) | p2_c_sc2d_70 / champ | 10+0.1 | 8,000 | 1673 / 5136 / 1191 | +20.96 [+17.12, +24.80] |
| pairs | [C2_60](../evidence/pairs/games/C2_60) | p2_c_sc2d_70 / champ | 60+0.6 | 1,000 | 148 / 742 / 110 | +13.21 [+4.71, +21.72] |
| gemini | [CONF_MAIN_10](../evidence/gemini/games/CONF_MAIN_10) | w5_free2_nothr_72 / t_3254 | 10+0.1 | 8,000 | 1866 / 5042 / 1092 | +33.72 [+29.74, +37.71] |
| gemini | [CONF_MAIN_60](../evidence/gemini/games/CONF_MAIN_60) | w5_free2_nothr_72 / t_3254 | 60+0.6 | 1,000 | 192 / 708 / 100 | +32.05 [+22.62, +41.53] |
| gemini | [CONF_MIN_10](../evidence/gemini/games/CONF_MIN_10) | w2_simd4z_only / t_3254 | 10+0.1 | 4,000 | 845 / 2539 / 616 | +19.91 [+14.43, +25.41] |
| gemini | [CONF_MIN_60](../evidence/gemini/games/CONF_MIN_60) | w2_simd4z_only / t_3254 | 60+0.6 | 1,000 | 180 / 674 / 146 | +11.82 [+1.62, +22.04] |
| gemini | [CONF_R2_10](../evidence/gemini/games/CONF_R2_10) | w8_h12z_pquiet_68 / t_3254 | 10+0.1 | 8,000 | 2049 / 4850 / 1101 | +41.37 [+37.28, +45.46] |
| gemini | [CONF_R2_60](../evidence/gemini/games/CONF_R2_60) | w8_h12z_pquiet_68 / t_3254 | 60+0.6 | 1,000 | 211 / 677 / 112 | +34.51 [+24.29, +44.79] |
| gemini | [CONF_R3_10](../evidence/gemini/games/CONF_R3_10) | w9_20zof_ppex_ph4_82 / t_3254 | 10+0.1 | 8,000 | 2305 / 4543 / 1152 | +50.43 [+46.02, +54.84] |
| gemini | [CONF_R3_60](../evidence/gemini/games/CONF_R3_60) | w9_20zof_ppex_ph4_82 / t_3254 | 60+0.6 | 1,000 | 228 / 657 / 115 | +39.43 [+28.78, +50.15] |
| gemini | [CONF_R4_10](../evidence/gemini/games/CONF_R4_10) | w10_ppfull_ph4bc_82 / t_3254 | 10+0.1 | 8,000 | 2495 / 4390 / 1115 | +60.54 [+56.08, +65.02] |
| gemini | [CONF_R4_60](../evidence/gemini/games/CONF_R4_60) | w10_ppfull_ph4bc_82 / t_3254 | 60+0.6 | 1,000 | 248 / 663 / 89 | +55.71 [+45.47, +66.06] |
| aclean | [CONF_STC](../evidence/aclean/games/CONF_STC) | aclean / base | 10+0.1 | 16,000 | 2548 / 11099 / 2353 | +4.23 [+1.70, +6.77] |
| aclean | [CONF_LTC](../evidence/aclean/games/CONF_LTC) | aclean / base | 60+0.6 | 1,000 | 119 / 776 / 105 | +4.86 [-3.07, +12.81] |

Release audit: **94,000 games and 13,384,195 plies** replayed; zero illegal moves. PGNs match their result JSON, clock headers and colour pairing. Each match directory includes an `openings.fens` extracted from the actual recorded positions; the parent `books/` directory retains the source books.

[CLAIMS.json](../evidence/CLAIMS.json) gives full binary hashes, opening-book hashes, counts, time forfeits and paired intervals. Original historical engine labels remain in outcome records. F is `p_w8_70_ac`; w10 is `w10_ppfull_ph4bc_82`; the earlier w8 baseline is `w8_h12z_pquiet_68`; `base` in AClean records is T3254.

The milestone and component gains are not additive. Head-to-head and common-baseline games are separate comparisons. Screens, ablations, later unsuccessful ideas and NPS measurements remain under each component's `games/` directory, with their original result JSONL and PGNs. Only rows above are presented here as confirmations.

Opening freshness and the original single-look protocols are historical study records. The release independently verifies the preserved games and outcomes; it does not recreate the original external sibling-file freshness census. No claim of a novel human chess principle follows from these engine comparisons.
