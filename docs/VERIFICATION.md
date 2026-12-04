# Release verification

Both operating-system checks used fresh source copies and no network access during compilation, fitting smoke checks or game replay.

| Check | macOS ARM64 | Linux x86-64 |
|---|---|---|
| 12 engine variants, Fastchess and both fitters built | Pass | Pass |
| Stored w10/F integer header regenerated exactly | Pass | Pass |
| F reconstructed from w10 + pairs + AClean | 62 source files equal | 62 source files equal |
| Both original fitters exercised on 1,024 fixed rows | Pass | Pass |
| Colour-paired F vs T3254 replay at 10+0.1 | 4 games, 582 legal plies | 4 games, 619 legal plies |

Each four-game replay scored 2 wins, 1 draw and 1 loss for F. These small runs are pipeline checks, not fresh strength confirmations. A separate initial eight-game native smoke also completed with 1,182 legal plies. The reports contain binary hashes, compiler versions, clocks, options and outcomes; the PGNs are included.

The native check copied the whole release payload without environments, history or compiled outputs. The Linux check copied the source and fixed smoke inputs needed to build every included engine/tool and reconstruct the deployed tables. `linux-source-correspondence.json` verifies 269 relevant inputs against the release files. Historical data integrity was checked separately by expanding and hashing all 20 compressed fitting inputs, totaling 1,708,118,594 raw bytes.

The confirmation audit replayed **94,000 games and 13,384,195 plies**. Zero illegal moves were found; PGN results, recorded outcomes and clock headers match. A separate check verifies opposite-colour opening pairs and coverage by included source books for all 20 confirmations. Full historical evidence retains 548,404 recorded games, including screens, unsuccessful candidates and later negatives.

No full numerical refit or full SPSA campaign was repeated for release verification. Exact table reconstruction uses stored fitted coefficients; the full data and source needed for new fits are included. Historical Linux binary hashes identify the original experiments; release rebuilds record their own hashes because naming, default options and toolchains differ.

Reports:

- [Native clean-room report](../verification/macos-cleanroom.json) and [PGN](../verification/macos-cleanroom.pgn)
- [Linux clean-room report](../verification/linux-cleanroom.json), [build hashes](../verification/linux-build.json), [replay report](../verification/linux-replay.json), and [PGN](../verification/linux-cleanroom.pgn)
- [Final component reconstruction](../verification/components.json), [Linux component reconstruction](../verification/linux-components.json), and [fit smoke](../verification/linux-fit-smoke.json)
- [Data integrity](../verification/data-integrity.json), [source correspondence](../verification/linux-source-correspondence.json), and [opening checks](../verification/openings.json)
- [All confirmed results](../evidence/CLAIMS.json) and [complete outcome inventory](../evidence/INVENTORY.json)
