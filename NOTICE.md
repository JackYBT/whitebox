# Licensing and attribution

WhiteBox is based on Stockfish 16, descended from Glaurung 2.1, under the GNU General Public License version 3 or later. Original copyright ownership and license notices remain in the source. `LICENSE` contains GPLv3; `engine/stockfish16/AUTHORS` preserves upstream public contributor attribution. WhiteBox is a modified derivative and is not endorsed by the Stockfish project.

Changes dated 2026-12-04 (WhiteBox 2, `whitebox2/WhiteBox2-on-sf16.diff`): T3254 tempo calibration, fitted w10 evaluation tables, piece-pair table and 26 retuned search/evaluation-scale constants; `whitebox2/WhiteBox2-defaults.diff` sets the UCI name to `WhiteBox 2` and defaults `Use NNUE` to false. Changes dated 2026-12-04 (WhiteBox v1): T3254 tempo calibration; compact castled-wing, six-phase, mobility, pawn and king-pawn terms; secondary king-conditioned tables, king-relative mirroring, enemy-queen split and pawn-pair evaluation; incremental caches; build, fitting, match and verification tools. AI agents (Claude Code, Codex, Gemini and Grok) were given one shared goal. Release-specific code, fitted tables and experiment data are GPL-3.0-or-later except where third-party terms state otherwise. Binary distributors must provide complete corresponding source, patches, build scripts, license and notices. This release contains source and data, not historical experiment executables.

The WhiteBox v1 release build's UCI engine name is exactly `WhiteBox`. It defaults NNUE off and compiles with NNUE embedding disabled. Original Stockfish source is preserved separately from applied patches and release branding.

| Component | Terms |
|---|---|
| Stockfish 16 | GPL-3.0-or-later; original source notices, `LICENSE`, `engine/stockfish16/AUTHORS` |
| python-chess 1.11.2 | GPL-3.0-or-later; `vendor/CHESS-LICENSE.txt` and source attribution |
| Fastchess and its bundled dependencies | MIT and included third-party notices; `vendor/fastchess/LICENSE`, `app/third_party/` |
| Stockfish 19 analysis source / inspector | GPLv3; `analysis/stockfish19/LICENSE`, source notices and AUTHORS; separate from the player |
| Optional network nn-1a298aa575a0.nnue | CC0-1.0; `docs/NETWORK-CC0.txt`; no network file bundled |
| Stored first-order discovery responses | Derived analysis of the CC0 network; no direct neural coefficients used in play |

Required upstream public author and copyright identities are attribution. Contact addresses and parenthesized account handles have been omitted from copied comments or metadata while retaining ownership and permission terms. Optional earlier-release notices remain in `later/` when that directory is included.

Primary provenance: [Stockfish sf_16](https://github.com/official-stockfish/Stockfish/tree/sf_16), [Stockfish networks and CC0 notice](https://github.com/official-stockfish/networks#readme). The supplied source, license and pinned hashes are authoritative inputs to the offline release.
