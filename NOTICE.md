# Licensing and attribution

ENGINE_NAME is a modified version of Stockfish 16, descended from Glaurung 2.1. Stockfish's original copyright and license notices remain in the source. The public contributors' names are retained in `engine/stockfish16/AUTHORS`; parenthesized account handles have been omitted. Existing license terms are unchanged.

Stockfish source is distributed under the GNU General Public License version 3 or, at the recipient's option, a later version. `LICENSE` contains the full GPLv3 text. Release-specific code, engine changes, fitted tables and experiment data are supplied under the same GPL-3.0-or-later terms, except where an included third-party license states otherwise. When distributing a binary, provide its complete corresponding source, build scripts, patches, notices and license. No binaries from the historical experiments are distributed in this source release.

Changes dated 2026-12-04: T3254 tempo calibration; fitted classical table evaluation and incremental caches; piece-pair evaluation; AClean search/evaluation constants; release build, reproduction and verification tools. AI agents (Claude Code, Codex, Gemini and Grok) worked toward one shared goal. These modifications are not endorsed by the Stockfish project. The release build changes the UCI engine name to `ENGINE_NAME <variant> (Stockfish) 16` and defaults `Use NNUE` to false. The original Makefile is used with embedding disabled and an adapter for one obsolete compiler flag.

Bundled dependencies:

| Component | License and notice |
|---|---|
| Stockfish 16 | GPL-3.0-or-later; `LICENSE`, source headers, `engine/stockfish16/AUTHORS` |
| python-chess 1.11.2 | GPL-3.0-or-later; `vendor/CHESS-LICENSE.txt`; public author attribution retained in source; contact metadata omitted |
| Fastchess | MIT; `vendor/fastchess/LICENSE`; its bundled fmt and Pyrrhic licenses remain under `app/third_party/` |
| Stockfish 19 optional labeller | Its source is GPLv3; not linked into the player |
| Stockfish network nn-1a298aa575a0.nnue | CC0-1.0, optional download; no copy included; `docs/NETWORK-CC0.txt` |

Contact addresses in third-party source comments or metadata have been omitted for release hygiene; copyright ownership and permission text are retained. Public upstream copyright identities are attribution, not private participant information. Do not remove them.

The network repository's [official notice](https://github.com/official-stockfish/networks#readme) states that its networks were uploaded under CC0. [Stockfish's official source and terms](https://github.com/official-stockfish/Stockfish/tree/sf_16) identify the engine license. These links are attribution and provenance, not runtime dependencies.
