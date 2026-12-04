// Fast C++ Offline Architectural Lab for NIGHT-20261203-GEMINI.
// Compiles with: clang++ -O3 -std=c++17 -pthread analysis/train_tables.cpp -o analysis/train_tables
// Fits L2-regularized WDL residual tables on top of T3254 against SF19 quiet + depth-9 WDL targets.
// Zero neural weights read or copied: purely black-box SF19 evaluation oracle outputs.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

static constexpr double K_SF16 = 0.00340; // Calibrated WDL logistic slope for SF16 internal units
static constexpr double K_SF19 = 0.00270; // Calibrated WDL logistic slope for SF19 static internal units

// Piece types: 0=P, 1=N, 2=B, 3=R, 4=Q, 5=K
struct Board {
    uint64_t bb[2][6]; // [color][pt]
    uint8_t ksq[2];    // 0..63 (a1=0 .. h8=63)
    uint8_t stm;       // 0=W, 1=B
    uint8_t castling;  // bit0=K, bit1=Q, bit2=k, bit3=q
};

static inline int popcount64(uint64_t x) { return __builtin_popcountll(x); }
static inline int lsb64(uint64_t x) { return __builtin_ctzll(x); }
static inline int pop_lsb(uint64_t& x) { int s = __builtin_ctzll(x); x &= x - 1; return s; }

static inline int sq_file(int s) { return s & 7; }
static inline int sq_rank(int s) { return s >> 3; }
static inline int flip_rank(int s) { return s ^ 56; }
static inline int rel_sq(int c, int s) { return c == 0 ? s : (s ^ 56); }
static inline int edge_dist(int f) { return f < 4 ? f : 7 - f; }

static bool parse_fen(const std::string& fen, Board& b) {
    std::memset(&b, 0, sizeof(b));
    int r = 7, f = 0;
    size_t i = 0;
    for (; i < fen.size() && fen[i] != ' '; ++i) {
        char ch = fen[i];
        if (ch == '/') { r--; f = 0; continue; }
        if (ch >= '1' && ch <= '8') { f += ch - '0'; continue; }
        int c = (ch >= 'A' && ch <= 'Z') ? 0 : 1;
        char lo = (c == 0) ? (ch - 'A' + 'a') : ch;
        int pt = -1;
        switch (lo) {
            case 'p': pt = 0; break;
            case 'n': pt = 1; break;
            case 'b': pt = 2; break;
            case 'r': pt = 3; break;
            case 'q': pt = 4; break;
            case 'k': pt = 5; break;
            default: return false;
        }
        int s = r * 8 + f;
        b.bb[c][pt] |= (1ULL << s);
        if (pt == 5) b.ksq[c] = (uint8_t)s;
        f++;
    }
    if (i + 1 < fen.size()) b.stm = (fen[i + 1] == 'w') ? 0 : 1;
    if (i + 3 < fen.size()) {
        for (size_t k = i + 3; k < fen.size() && fen[k] != ' '; ++k) {
            if (fen[k] == 'K') b.castling |= 1;
            else if (fen[k] == 'Q') b.castling |= 2;
            else if (fen[k] == 'k') b.castling |= 4;
            else if (fen[k] == 'q') b.castling |= 8;
        }
    }
    return true;
}

// King zones on horizontally-mirrored king square (file in 0..3, rank in 0..7)
static inline int king_zone_3(int mk) {
    int r = mk >> 3, f = mk & 7;
    if (r >= 2) return 2;        // Active (ranks 3..8)
    if (f == 3) return 1;        // Center (d1-d2 / e1-e2)
    return 0;                    // Castled wing (a1-c2 / f1-h2)
}

static inline int king_zone_4(int mk) {
    int r = mk >> 3, f = mk & 7;
    if (r >= 2) return 3;        // Active (ranks 3..8)
    if (f == 3) return 2;        // Center (d1-d2 / e1-e2)
    if (f == 2) return 1;        // InnerWing (c1-c2 / f1-f2)
    return 0;                    // Corner (a1-b2 / g1-h2)
}

static inline int king_zone_6(int mk) {
    int r = mk >> 3, f = mk & 7;
    if (r >= 4) return 5;        // Invading (ranks 5..8)
    if (r >= 2) return 4;        // Midboard (ranks 3..4)
    if (f == 3) return 3;        // Center (d1-d2 / e1-e2)
    if (f == 2) return 2;        // InnerWing (c1-c2 / f1-f2)
    if (r == 1) return 1;        // CornerLoft (a2-b2 / g2-h2)
    return 0;                    // CornerBack (a1-b1 / g1-h1)
}

// Piece index inside 608-slot per-zone KPSQ block:
// Own: P(48: ranks 1..6 -> 0..47), N(64), B(64), R(64), Q(64) -> 304
// Opp: P(48), N(64), B(64), R(64), Q(64) -> 304
// Total per zone = 608
static inline int kpsq_slot(int is_opp, int pt, int sq) {
    int base = is_opp * 304;
    if (pt == 0) {
        int r = (sq >> 3) - 1;
        if (r < 0 || r > 5) return -1;
        return base + r * 8 + (sq & 7);
    }
    return base + 48 + (pt - 1) * 64 + sq;
}

// Base PSQT slot (208): P(48, asymmetric a..h), N/B/R/Q/K(5 * 32, edge-mirrored a..d)
static inline int base_psqt_slot(int pt, int sq) {
    if (pt == 0) {
        int r = (sq >> 3) - 1;
        if (r < 0 || r > 5) return -1;
        return r * 8 + (sq & 7);
    }
    int r = sq >> 3;
    int ef = edge_dist(sq & 7);
    return 48 + (pt - 1) * 32 + r * 4 + ef;
}

struct Sample {
    Board board;
    float v16_nt_w;     // SF16 classical White POV (no tempo)
    float w_mg;         // Exact MG weight = (phase/128)*(200-r50)/214
    float w_eg;         // Exact EG weight = ((128-phase)/128)*(sf/64)*(200-r50)/214
    float y_quiet;      // sigmoid(K_SF19 * v19_sym_w)
    float y_actual;     // sigmoid(K_SF19 * v19_actual_w) — ZERO phantom turn-flip capture!
    float y_d9;         // SF19 depth-9 exact WDL expected score
    float y_game;       // Actual game result (0, 0.5, 1)
    float cp19_d9;      // Clipped SF19 d9 cp (White POV)
    float cp16_d9;      // Clipped T3254 d9 cp (White POV)
    float v19_tmp;      // 0.5*(sf19(p)+sf19(flip))
    int16_t terms[32];  // SF16 subterms [0..31] from corpus_sf16.bin
    int16_t cfeats[230]; // 230 exact SF16 classical table & harmony counts
    int16_t w3c[128];    // 128 Wave 3 coord/attack/king-danger counts
    uint8_t q_side[2];   // 1 if side c has >=1 queen
    uint8_t n_pcs;       // total pieces on board (2..32)
    uint8_t is_val;
    uint8_t has_d9;
    uint8_t u;
    uint8_t queens;
};

struct FeatEntry {
    int32_t idx;
    float val;
};

// Feature Family Layout (bitmask controlled!)
// Bit 0 (1):    F0  BASE_PSQT     (208 Scores)
// Bit 1 (2):    F1  KPSQ_FLANK    (608 Scores: 1 mirrored zone)
// Bit 2 (4):    F2  KPSQ_3Z       (1824 Scores: 3 mirrored zones)
// Bit 3 (8):    F3  KPSQ_4Z       (2432 Scores: 4 mirrored zones)
// Bit 4 (16):   F4  KPSQ_6Z       (3648 Scores: 6 mirrored zones)
// Bit 5 (32):   F5  KBOX_5x5      (250 Scores: 10 x 5x5 relative king-box)
// Bit 6 (64):   F6  PAWN_PAIRS    (390 Scores: own-own 174 + own-opp 216, cached in Pawns::Table)
// Bit 7 (128):  F7  SHELTER_2D    (147 Scores: 3 x 7 x 7 shelter x storm, cached in Pawns::Entry)
// Bit 8 (256):  F8  QLESS_PSQT    (208 Scores: queenless PSQT delta)
// Bit 9 (512):  F9  OPEN_PSQT     (208 Scores: opening u>16 PSQT delta)
// Bit 10 (1024):F10 MAT_IMB       (41 Scores: 5 piece values + 21 quadOurs + 15 quadTheirs, cached in Material::Table)
// Bit 11 (2048):F11 KK_CASTLE     (152 Scores: KK rel 120 + zone x zone x flank 32)
// Bit 12 (4096):F12 KING_SQ_Q     (128 Scores: king 32 x 4 queen/phase buckets)
// Bit 13 (8192):F13 FAST_STRAT    (64 Scores: opp-castle storm, rook-vs-eking file, bishop-pair x pawns, etc.)
// Bit 14 (16384):F14 TERM_CAL     (16 Scores: linear recalibration of SF16 existing subterms)

struct Layout {
    uint64_t mask = 0;
    int off[48];
    int sz[48];
    int total_scores = 0;

    void init(uint64_t m) {
        mask = m;
        const int sizes[48] = {
            208, 608, 1824, 2432, 3648, 250, 390, 147, 208, 208,
            41, 152, 128, 64, 16, 206, 24, 36, 112, 34, 7296, 832, 4864,
            500, 416, 3040, 206,
            4864, 7296, 9728, 294, 40,
            909, 9728, 12160, 14592, 832, 48, 19456,
            832, 832, 288, 256, 500, 561, 0, 0, 0
        };
        total_scores = 0;
        for (int i = 0; i < 48; ++i) {
            if (mask & (1ULL << i)) {
                off[i] = total_scores;
                sz[i] = sizes[i];
                total_scores += sizes[i];
            } else {
                off[i] = -1;
                sz[i] = 0;
            }
        }
    }
};

static inline void add_f(std::vector<FeatEntry>& fv, int idx, float val) {
    fv.push_back({idx, val});
}

// Compute shelter/storm ranks exactly as in SF16 pawns.cpp:230-250
static void extract_shelter_ranks(const Board& b, int us, int out_our[3], int out_their[3]) {
    int them = us ^ 1;
    int ksq = b.ksq[us];
    int kr = sq_rank(rel_sq(us, ksq));
    int kf = sq_file(ksq);
    int center = std::clamp(kf, 1, 6);
    int flip = (kf >= 4) ? 1 : 0; // mirror so idx 0 = outer edge file, 1 = king file, 2 = inner file
    // Mask out pawns behind our king
    uint64_t ourP = b.bb[us][0];
    uint64_t theirP = b.bb[them][0];
    // Pawn attacks of them (matching pawns.cpp:236 ourPawns &= ~pawnAttacks[Them])
    uint64_t themAtk = (them == 0)
        ? (((theirP & ~0x0101010101010101ULL) << 7) | ((theirP & ~0x8080808080808080ULL) << 9))
        : (((theirP & ~0x0101010101010101ULL) >> 9) | ((theirP & ~0x8080808080808080ULL) >> 7));
    uint64_t ourSafe = ourP & ~themAtk;

    for (int df = -1; df <= 1; ++df) {
        int f = center + df;
        int rel_idx = flip ? (1 - df) : (1 + df); // 0=outer (toward nearest edge), 1=center, 2=inner
        uint64_t fmask = 0x0101010101010101ULL << f;
        // Frontmost from Them POV = lowest relative rank >= kr (closest to our back rank, not behind king)
        int our_r = 0;
        uint64_t op = ourSafe & fmask;
        while (op) {
            int s = pop_lsb(op);
            int rr = sq_rank(rel_sq(us, s));
            if (rr >= kr && (our_r == 0 || rr < our_r)) our_r = rr;
        }
        int their_r = 0;
        uint64_t tp = theirP & fmask;
        while (tp) {
            int s = pop_lsb(tp);
            int rr = sq_rank(rel_sq(us, s));
            if (rr >= kr && (their_r == 0 || rr < their_r)) their_r = rr;
        }
        if (our_r > 6) our_r = 6;
        if (their_r > 6) their_r = 6;
        out_our[rel_idx] = our_r;
        out_their[rel_idx] = their_r;
    }
}

// Extract sparse symmetric features for one position (White - Black).
static void extract_features(const Sample& smp, const Layout& L, std::vector<FeatEntry>& fv) {
    fv.clear();
    const Board& b = smp.board;
    const uint64_t M = L.mask;

    // Precompute king info for both colors
    int rksq[2], kflip[2], mk[2], kz3[2], kz4[2], kz6[2];
    for (int c = 0; c < 2; ++c) {
        rksq[c] = rel_sq(c, b.ksq[c]);
        kflip[c] = (sq_file(rksq[c]) >= 4) ? 7 : 0;
        mk[c] = rksq[c] ^ kflip[c];
        kz3[c] = king_zone_3(mk[c]);
        kz4[c] = king_zone_4(mk[c]);
        kz6[c] = king_zone_6(mk[c]);
    }

    float open_w = (smp.u > 16) ? float(smp.u - 16) / 8.0f : 0.0f;
    bool qless = (smp.queens == 0);
    bool endg12 = (smp.n_pcs <= 12);
    int tot_pawns = popcount64(b.bb[0][0]) + popcount64(b.bb[1][0]);
    float closed_w = (tot_pawns > 8) ? float(std::min(tot_pawns - 8, 8)) / 8.0f : 0.0f;
    int kz5[2], kz6q[2], kz8[2], kz12[2];
    for (int c = 0; c < 2; ++c) {
        int r = mk[c] >> 3, f = mk[c] & 7;
        kz5[c]  = (r >= 4) ? 4 : (r >= 2 ? 3 : (f == 3 ? 2 : (f == 2 ? 1 : 0)));
        kz6q[c] = (r >= 5) ? 5 : (r >= 3 ? 4 : (r == 2 ? 3 : (f == 3 ? 2 : (f == 2 ? 1 : 0))));
        kz8[c]  = (r >= 4) ? (f >= 2 ? 7 : 6) : (r >= 2 ? (f >= 2 ? 5 : 4) : f);
        kz12[c] = (r >= 4) ? (f >= 2 ? 11 : 10) : (r >= 2 ? (f >= 2 ? 9 : 8) : (r * 4 + f));
    }
    int same_flank = (kflip[0] == kflip[1]) ? 1 : 0;
    int kz16[2], kz20of[2], kz24of[2], kz32[2];
    for (int c = 0; c < 2; ++c) {
        int r = mk[c] >> 3, f = mk[c] & 7;
        kz16[c]   = (r >= 5) ? (f >= 2 ? 15 : 14) : (r >= 3 ? (f >= 2 ? 13 : 12) : (r * 4 + f));
        kz20of[c] = (r >= 4) ? (f >= 2 ? 19 : 18) : (r >= 2 ? (f >= 2 ? 17 : 16) : ((same_flank ? 0 : 8) + r * 4 + f));
        kz24of[c] = (r >= 5) ? (f >= 2 ? 23 : 22) : (r >= 3 ? (f >= 2 ? 21 : 20) : (r == 2 ? (16 + f) : ((same_flank ? 0 : 8) + r * 4 + f)));
        kz32[c]   = r * 4 + f;
    }
    bool opp_flank_mg = (!same_flank) && ((mk[0] >> 3) <= 3) && ((mk[1] >> 3) <= 3);
    bool opp_bish = false;
    if (popcount64(b.bb[0][2]) == 1 && popcount64(b.bb[1][2]) == 1) {
        uint64_t dark = 0xAA55AA55AA55AA55ULL;
        bool wb_d = (b.bb[0][2] & dark) != 0;
        bool bb_d = (b.bb[1][2] & dark) != 0;
        opp_bish = (wb_d != bb_d);
    }
    float few_pawns_w = (tot_pawns < 8) ? float(std::min(8 - tot_pawns, 8)) / 8.0f : 0.0f;
    bool late_qmg = (smp.queens >= 2) && (smp.u <= 16);
    uint64_t allP = b.bb[0][0] | b.bb[1][0];
    int cen_pawns = popcount64(allP & (0x0808080808080808ULL | 0x1010101010101010ULL));
    bool open_cen = (cen_pawns <= 2);
    int n_rooks = popcount64(b.bb[0][3] | b.bb[1][3]);
    int n_knights = popcount64(b.bb[0][1] | b.bb[1][1]);
    int n_bishops = popcount64(b.bb[0][2] | b.bb[1][2]);
    bool rook_eg = (smp.queens == 0 && n_rooks >= 1 && (n_knights + n_bishops) == 0);
    bool minor_eg = (smp.queens == 0 && n_rooks == 0);
    bool one_q = (smp.queens == 1);
    bool dbl_rook = (n_rooks >= 3);
    bool bish_heavy = (n_bishops >= 3);
    bool knight_heavy = (n_knights >= 3);
    bool locked_cen = (popcount64(allP & 0x3C3C3C3C3C3C3C3CULL) >= 6);

    // Piece loop over both colors and all piece types 0..5
    for (int c = 0; c < 2; ++c) {
        float sgn = (c == 0) ? 1.0f : -1.0f;
        int opp = c ^ 1;
        for (int pt = 0; pt < 6; ++pt) {
            uint64_t bb = b.bb[c][pt];
            while (bb) {
                int s = pop_lsb(bb);
                int rs = rel_sq(c, s);

                if (M & (1u << 0)) { // F0 BASE_PSQT
                    int sl = base_psqt_slot(pt, rs);
                    if (sl >= 0) add_f(fv, L.off[0] + sl, sgn);
                }
                if ((M & (1u << 8)) && qless) { // F8 QLESS_PSQT
                    int sl = base_psqt_slot(pt, rs);
                    if (sl >= 0) add_f(fv, L.off[8] + sl, sgn);
                }
                if ((M & (1u << 9)) && open_w > 0.0f) { // F9 OPEN_PSQT
                    int sl = base_psqt_slot(pt, rs);
                    if (sl >= 0) add_f(fv, L.off[9] + sl, sgn * open_w);
                }
                if (M & (1u << 21)) { // F21 PSQT_4PHASE (4 piece-count buckets: 0..8, 9..16, 17..24, 25..32)
                    int sl = base_psqt_slot(pt, rs);
                    int pb = std::min((int(smp.n_pcs) - 1) / 8, 3);
                    if (sl >= 0) add_f(fv, L.off[21] + pb * 208 + sl, sgn);
                }
                if (M & (1u << 24)) { // F24 FREE2_PSQT: slot0=ENDG (n_pcs<=12), slot1=CLOSED (pawns>8)
                    int sl = base_psqt_slot(pt, rs);
                    if (sl >= 0) {
                        if (endg12) add_f(fv, L.off[24] + sl, sgn);
                        if (closed_w > 0.0f) add_f(fv, L.off[24] + 208 + sl, sgn * closed_w);
                    }
                }
                if (M & (1ULL << 36)) { // F36 PHASE4_EXTRA (832 Scores)
                    int sl = base_psqt_slot(pt, rs);
                    if (sl >= 0) {
                        if (opp_flank_mg) add_f(fv, L.off[36] + sl, sgn);
                        if (opp_bish)     add_f(fv, L.off[36] + 208 + sl, sgn);
                        if (few_pawns_w > 0.0f) add_f(fv, L.off[36] + 416 + sl, sgn * few_pawns_w);
                        if (late_qmg)     add_f(fv, L.off[36] + 624 + sl, sgn);
                    }
                }
                if (M & (1ULL << 39)) { // F39 PHASE4_B (832 Scores: OPEN_CENTER, ROOK_EG, MINOR_EG, ONE_QUEEN)
                    int sl = base_psqt_slot(pt, rs);
                    if (sl >= 0) {
                        if (open_cen) add_f(fv, L.off[39] + sl, sgn);
                        if (rook_eg)  add_f(fv, L.off[39] + 208 + sl, sgn);
                        if (minor_eg) add_f(fv, L.off[39] + 416 + sl, sgn);
                        if (one_q)    add_f(fv, L.off[39] + 624 + sl, sgn);
                    }
                }
                if (M & (1ULL << 40)) { // F40 PHASE4_C (832 Scores: DOUBLE_ROOK, BISH_HEAVY, KNIGHT_HEAVY, LOCKED_CENTER)
                    int sl = base_psqt_slot(pt, rs);
                    if (sl >= 0) {
                        if (dbl_rook)     add_f(fv, L.off[40] + sl, sgn);
                        if (bish_heavy)   add_f(fv, L.off[40] + 208 + sl, sgn);
                        if (knight_heavy) add_f(fv, L.off[40] + 416 + sl, sgn);
                        if (locked_cen)   add_f(fv, L.off[40] + 624 + sl, sgn);
                    }
                }

                if (pt < 5) {
                    int sq_own = rs ^ kflip[c];
                    int sq_opp = rel_sq(opp, s) ^ kflip[opp];

                    if (M & (1u << 1)) { // F1 KPSQ_FLANK
                        int sl1 = kpsq_slot(0, pt, sq_own);
                        int sl2 = kpsq_slot(1, pt, sq_opp);
                        if (sl1 >= 0) add_f(fv, L.off[1] + sl1, sgn);
                        if (sl2 >= 0) add_f(fv, L.off[1] + sl2, -sgn);
                    }
                    if (M & (1u << 2)) { // F2 KPSQ_3Z
                        int sl1 = kpsq_slot(0, pt, sq_own);
                        int sl2 = kpsq_slot(1, pt, sq_opp);
                        if (sl1 >= 0) add_f(fv, L.off[2] + kz3[c] * 608 + sl1, sgn);
                        if (sl2 >= 0) add_f(fv, L.off[2] + kz3[opp] * 608 + sl2, -sgn);
                    }
                    if (M & (1u << 3)) { // F3 KPSQ_4Z
                        int sl1 = kpsq_slot(0, pt, sq_own);
                        int sl2 = kpsq_slot(1, pt, sq_opp);
                        if (sl1 >= 0) add_f(fv, L.off[3] + kz4[c] * 608 + sl1, sgn);
                        if (sl2 >= 0) add_f(fv, L.off[3] + kz4[opp] * 608 + sl2, -sgn);
                    }
                    if (M & (1u << 4)) { // F4 KPSQ_6Z
                        int sl1 = kpsq_slot(0, pt, sq_own);
                        int sl2 = kpsq_slot(1, pt, sq_opp);
                        if (sl1 >= 0) add_f(fv, L.off[4] + kz6[c] * 608 + sl1, sgn);
                        if (sl2 >= 0) add_f(fv, L.off[4] + kz6[opp] * 608 + sl2, -sgn);
                    }
                    if (M & (1u << 20)) { // F20 KPSQ_12Z (12 mirrored zones: a1..d1, a2..d2, ab34, cd34, ab58, cd58, 7296 Scores!)
                        int sl1 = kpsq_slot(0, pt, sq_own);
                        int sl2 = kpsq_slot(1, pt, sq_opp);
                        if (sl1 >= 0) add_f(fv, L.off[20] + kz12[c] * 608 + sl1, sgn);
                        if (sl2 >= 0) add_f(fv, L.off[20] + kz12[opp] * 608 + sl2, -sgn);
                    }
                    if (M & (1ULL << 33)) { // F33 KPSQ_16Z (9728 Scores)
                        int sl1 = kpsq_slot(0, pt, sq_own);
                        int sl2 = kpsq_slot(1, pt, sq_opp);
                        if (sl1 >= 0) add_f(fv, L.off[33] + kz16[c] * 608 + sl1, sgn);
                        if (sl2 >= 0) add_f(fv, L.off[33] + kz16[opp] * 608 + sl2, -sgn);
                    }
                    if (M & (1ULL << 34)) { // F34 KPSQ_20Z_OPPFLANK (12160 Scores)
                        int sl1 = kpsq_slot(0, pt, sq_own);
                        int sl2 = kpsq_slot(1, pt, sq_opp);
                        if (sl1 >= 0) add_f(fv, L.off[34] + kz20of[c] * 608 + sl1, sgn);
                        if (sl2 >= 0) add_f(fv, L.off[34] + kz20of[opp] * 608 + sl2, -sgn);
                    }
                    if (M & (1ULL << 35)) { // F35 KPSQ_24Z_OPPFLANK (14592 Scores)
                        int sl1 = kpsq_slot(0, pt, sq_own);
                        int sl2 = kpsq_slot(1, pt, sq_opp);
                        if (sl1 >= 0) add_f(fv, L.off[35] + kz24of[c] * 608 + sl1, sgn);
                        if (sl2 >= 0) add_f(fv, L.off[35] + kz24of[opp] * 608 + sl2, -sgn);
                    }
                    if (M & (1ULL << 38)) { // F38 KPSQ_32Z_EXACT (19456 Scores)
                        int sl1 = kpsq_slot(0, pt, sq_own);
                        int sl2 = kpsq_slot(1, pt, sq_opp);
                        if (sl1 >= 0) add_f(fv, L.off[38] + kz32[c] * 608 + sl1, sgn);
                        if (sl2 >= 0) add_f(fv, L.off[38] + kz32[opp] * 608 + sl2, -sgn);
                    }
                    if (M & (1u << 25)) { // F25 KPSQ_5Z (a1-b2, c1-c2, d1-d2, rank3-4, rank5-8)
                        int sl1 = kpsq_slot(0, pt, sq_own);
                        int sl2 = kpsq_slot(1, pt, sq_opp);
                        if (sl1 >= 0) add_f(fv, L.off[25] + kz5[c] * 608 + sl1, sgn);
                        if (sl2 >= 0) add_f(fv, L.off[25] + kz5[opp] * 608 + sl2, -sgn);
                    }
                    if (M & (1u << 27)) { // F27 KPSQ_4Z_QSPLIT (4 king zones x 2 opp_has_queen = 8 buckets, 4864 Scores)
                        int z_c   = kz4[c]   * 2 + smp.q_side[opp];
                        int z_opp = kz4[opp] * 2 + smp.q_side[c];
                        int sl1 = kpsq_slot(0, pt, sq_own);
                        int sl2 = kpsq_slot(1, pt, sq_opp);
                        if (sl1 >= 0) add_f(fv, L.off[27] + z_c * 608 + sl1, sgn);
                        if (sl2 >= 0) add_f(fv, L.off[27] + z_opp * 608 + sl2, -sgn);
                    }
                    if (M & (1u << 28)) { // F28 KPSQ_6Z_QSPLIT (6 king zones x 2 opp_has_queen = 12 buckets, 7296 Scores)
                        int z_c   = kz6q[c]   * 2 + smp.q_side[opp];
                        int z_opp = kz6q[opp] * 2 + smp.q_side[c];
                        int sl1 = kpsq_slot(0, pt, sq_own);
                        int sl2 = kpsq_slot(1, pt, sq_opp);
                        if (sl1 >= 0) add_f(fv, L.off[28] + z_c * 608 + sl1, sgn);
                        if (sl2 >= 0) add_f(fv, L.off[28] + z_opp * 608 + sl2, -sgn);
                    }
                    if (M & (1u << 22)) { // F22 KPSQ_8Z (8 mirrored zones non-Q-split, 4864 Scores)
                        int sl1 = kpsq_slot(0, pt, sq_own);
                        int sl2 = kpsq_slot(1, pt, sq_opp);
                        if (sl1 >= 0) add_f(fv, L.off[22] + kz8[c] * 608 + sl1, sgn);
                        if (sl2 >= 0) add_f(fv, L.off[22] + kz8[opp] * 608 + sl2, -sgn);
                    }
                    if (M & (1u << 29)) { // F29 KPSQ_8Z_QSPLIT (8 mirrored zones x 2 opp_has_queen = 16 buckets, 9728 Scores)
                        int z_c   = kz8[c]   * 2 + smp.q_side[opp];
                        int z_opp = kz8[opp] * 2 + smp.q_side[c];
                        int sl1 = kpsq_slot(0, pt, sq_own);
                        int sl2 = kpsq_slot(1, pt, sq_opp);
                        if (sl1 >= 0) add_f(fv, L.off[29] + z_c * 608 + sl1, sgn);
                        if (sl2 >= 0) add_f(fv, L.off[29] + z_opp * 608 + sl2, -sgn);
                    }
                    if (M & (1u << 5)) { // F5 KBOX_5x5
                        // Relative to own king (mirrored to own king flank)
                        int dx1 = sq_file(sq_own) - sq_file(mk[c]);
                        int dy1 = sq_rank(sq_own) - sq_rank(mk[c]);
                        if (dx1 >= -2 && dx1 <= 2 && dy1 >= -1 && dy1 <= 3) {
                            int sl = pt * 25 + (dy1 + 1) * 5 + (dx1 + 2);
                            add_f(fv, L.off[5] + sl, sgn);
                        }
                        // Relative to enemy king (from enemy king POV, mirrored to enemy king flank)
                        int dx2 = sq_file(sq_opp) - sq_file(mk[opp]);
                        int dy2 = sq_rank(sq_opp) - sq_rank(mk[opp]);
                        if (dx2 >= -2 && dx2 <= 2 && dy2 >= -1 && dy2 <= 3) {
                            int sl = 125 + pt * 25 + (dy2 + 1) * 5 + (dx2 + 2);
                            add_f(fv, L.off[5] + sl, -sgn);
                        }
                    }
                    if (M & (1u << 23)) { // F23 KBOX_5x5_QSPLIT (split by opp_has_queen: 0% extra NPS!)
                        int dx1 = sq_file(sq_own) - sq_file(mk[c]);
                        int dy1 = sq_rank(sq_own) - sq_rank(mk[c]);
                        if (dx1 >= -2 && dx1 <= 2 && dy1 >= -1 && dy1 <= 3) {
                            int sl = smp.q_side[opp] * 250 + pt * 25 + (dy1 + 1) * 5 + (dx1 + 2);
                            add_f(fv, L.off[23] + sl, sgn);
                        }
                        int dx2 = sq_file(sq_opp) - sq_file(mk[opp]);
                        int dy2 = sq_rank(sq_opp) - sq_rank(mk[opp]);
                        if (dx2 >= -2 && dx2 <= 2 && dy2 >= -1 && dy2 <= 3) {
                            int sl = smp.q_side[c] * 250 + 125 + pt * 25 + (dy2 + 1) * 5 + (dx2 + 2);
                            add_f(fv, L.off[23] + sl, -sgn);
                        }
                    }
                    if ((M & (1ULL << 43)) && pt >= 1 && !same_flank) { // F43 KBOX_OPPFLANK_PCS (500 Scores: pieces only when kings on opposite flanks!)
                        int dx1 = sq_file(sq_own) - sq_file(mk[c]);
                        int dy1 = sq_rank(sq_own) - sq_rank(mk[c]);
                        if (dx1 >= -2 && dx1 <= 2 && dy1 >= -1 && dy1 <= 3) {
                            int sl = smp.q_side[opp] * 250 + pt * 25 + (dy1 + 1) * 5 + (dx1 + 2);
                            add_f(fv, L.off[43] + sl, sgn);
                        }
                        int dx2 = sq_file(sq_opp) - sq_file(mk[opp]);
                        int dy2 = sq_rank(sq_opp) - sq_rank(mk[opp]);
                        if (dx2 >= -2 && dx2 <= 2 && dy2 >= -1 && dy2 <= 3) {
                            int sl = smp.q_side[c] * 250 + 125 + pt * 25 + (dy2 + 1) * 5 + (dx2 + 2);
                            add_f(fv, L.off[43] + sl, -sgn);
                        }
                    }
                }
            }
        }
    }

    // F6 PAWN_PAIRS (390 Scores: own-own 174 + own-opp 216, cached in Pawns::Table)
    if (M & (1u << 6)) {
        for (int c = 0; c < 2; ++c) {
            float sgn = (c == 0) ? 1.0f : -1.0f;
            int opp = c ^ 1;
            int our_sq[8], our_n = 0;
            int opp_sq[8], opp_n = 0;
            uint64_t p1 = b.bb[c][0], p2 = b.bb[opp][0];
            while (p1 && our_n < 8) our_sq[our_n++] = rel_sq(c, pop_lsb(p1));
            while (p2 && opp_n < 8) opp_sq[opp_n++] = rel_sq(c, pop_lsb(p2));

            // Own-Own pairs (unique unordered pairs i < j)
            for (int i = 0; i < our_n; ++i) {
                int f1 = sq_file(our_sq[i]), r1 = sq_rank(our_sq[i]) - 1;
                if (r1 < 0 || r1 > 5) continue;
                for (int j = i + 1; j < our_n; ++j) {
                    int f2 = sq_file(our_sq[j]), r2 = sq_rank(our_sq[j]) - 1;
                    if (r2 < 0 || r2 > 5) continue;
                    int df = std::abs(f1 - f2);
                    if (df > 2) continue;
                    int is_cen = ((f1 >= 2 && f1 <= 5) && (f2 >= 2 && f2 <= 5)) ? 1 : 0;
                    int sl = -1;
                    if (df == 0) {
                        int a = std::min(r1, r2), d = std::max(r1, r2);
                        // 15 unordered pairs (a < d)
                        int idx = a * (11 - a) / 2 + (d - a - 1);
                        sl = idx; // 0..14
                    } else if (df == 1) {
                        int a = (f1 < f2) ? r1 : r2;
                        int d = (f1 < f2) ? r2 : r1;
                        // symmetric across left/right mirror: orient from edge toward center
                        if (std::min(f1, f2) >= 4) std::swap(a, d);
                        sl = 15 + a * 6 + d; // 15..50
                    } else { // df == 2
                        int a = (f1 < f2) ? r1 : r2;
                        int d = (f1 < f2) ? r2 : r1;
                        if (std::min(f1, f2) + 1 >= 4) std::swap(a, d);
                        sl = 51 + a * 6 + d; // 51..86
                    }
                    add_f(fv, L.off[6] + is_cen * 87 + sl, sgn);
                }
            }

            // Own-Enemy pairs (df in 0..2)
            for (int i = 0; i < our_n; ++i) {
                int f1 = sq_file(our_sq[i]), r1 = sq_rank(our_sq[i]) - 1;
                if (r1 < 0 || r1 > 5) continue;
                for (int j = 0; j < opp_n; ++j) {
                    int f2 = sq_file(opp_sq[j]), r2 = sq_rank(opp_sq[j]) - 1;
                    if (r2 < 0 || r2 > 5) continue;
                    int df = std::abs(f1 - f2);
                    if (df > 2) continue;
                    int is_cen = ((f1 >= 2 && f1 <= 5) && (f2 >= 2 && f2 <= 5)) ? 1 : 0;
                    int sl = df * 36 + r1 * 6 + r2; // 0..107
                    add_f(fv, L.off[6] + 174 + is_cen * 108 + sl, sgn);
                }
            }
        }
    }

    // F32 PAWN_PAIRS_EXACT (909 Scores: 297 own-own + 612 own-opp, exact mirrored file, 0.000% extra NPS!)
    if (M & (1ULL << 32)) {
        static constexpr int opp_f_off[4] = {0, 3, 7, 12};
        static constexpr int opp_f_min[4] = {0, 0, 0, 1};
        for (int c = 0; c < 2; ++c) {
            float sgn = (c == 0) ? 1.0f : -1.0f;
            int opp = c ^ 1;
            int our_sq[8], our_n = 0, opp_sq[8], opp_n = 0;
            uint64_t p1 = b.bb[c][0], p2 = b.bb[opp][0];
            while (p1 && our_n < 8) our_sq[our_n++] = rel_sq(c, pop_lsb(p1));
            while (p2 && opp_n < 8) opp_sq[opp_n++] = rel_sq(c, pop_lsb(p2));
            for (int i = 0; i < our_n; ++i) {
                int f1 = sq_file(our_sq[i]), r1 = sq_rank(our_sq[i]) - 1;
                if (r1 < 0 || r1 > 5) continue;
                for (int j = i + 1; j < our_n; ++j) {
                    int f2 = sq_file(our_sq[j]), r2 = sq_rank(our_sq[j]) - 1;
                    if (r2 < 0 || r2 > 5) continue;
                    int df = std::abs(f1 - f2);
                    if (df > 2) continue;
                    int sl = -1;
                    if (df == 0) {
                        int mf = (f1 < 4) ? f1 : (7 - f1);
                        int a = std::min(r1, r2), d = std::max(r1, r2);
                        sl = mf * 15 + a * (11 - a) / 2 + (d - a - 1); // 0..59
                    } else if (df == 1) {
                        int lf = std::min(f1, f2);
                        int lr = (f1 < f2) ? r1 : r2, rr = (f1 < f2) ? r2 : r1;
                        if (lf >= 4) { lf = 6 - lf; std::swap(lr, rr); }
                        if (lf < 3) sl = 60 + lf * 36 + lr * 6 + rr; // 60..167
                        else { int a = std::min(lr, rr), d = std::max(lr, rr); sl = 168 + a * (13 - a) / 2 + (d - a); } // 168..188
                    } else {
                        int lf = std::min(f1, f2);
                        int lr = (f1 < f2) ? r1 : r2, rr = (f1 < f2) ? r2 : r1;
                        if (lf >= 3) { lf = 5 - lf; std::swap(lr, rr); }
                        sl = 189 + lf * 36 + lr * 6 + rr; // 189..296
                    }
                    add_f(fv, L.off[32] + sl, sgn);
                }
            }
            for (int i = 0; i < our_n; ++i) {
                int f1 = sq_file(our_sq[i]), r1 = sq_rank(our_sq[i]) - 1;
                if (r1 < 0 || r1 > 5) continue;
                for (int j = 0; j < opp_n; ++j) {
                    int f2 = sq_file(opp_sq[j]), r2 = sq_rank(opp_sq[j]) - 1;
                    if (r2 < 0 || r2 > 5) continue;
                    if (std::abs(f1 - f2) > 2) continue;
                    int mf1 = f1, mf2 = f2;
                    if (mf1 >= 4) { mf1 = 7 - mf1; mf2 = 7 - mf2; }
                    int fidx = opp_f_off[mf1] + (mf2 - opp_f_min[mf1]); // 0..16
                    add_f(fv, L.off[32] + 297 + fidx * 36 + r1 * 6 + r2, sgn);
                }
            }
        }
    }

    // F41 PAWN_PAIRS_DF3 (288 Scores: df==3 exact mirrored files, 108 own-own + 180 own-opp)
    if (M & (1ULL << 41)) {
        for (int c = 0; c < 2; ++c) {
            float sgn = (c == 0) ? 1.0f : -1.0f;
            int opp = c ^ 1;
            int our_sq[8], our_n = 0, opp_sq[8], opp_n = 0;
            uint64_t p1 = b.bb[c][0], p2 = b.bb[opp][0];
            while (p1 && our_n < 8) our_sq[our_n++] = rel_sq(c, pop_lsb(p1));
            while (p2 && opp_n < 8) opp_sq[opp_n++] = rel_sq(c, pop_lsb(p2));
            for (int i = 0; i < our_n; ++i) {
                int f1 = sq_file(our_sq[i]), r1 = sq_rank(our_sq[i]) - 1;
                if (r1 < 0 || r1 > 5) continue;
                for (int j = i + 1; j < our_n; ++j) {
                    int f2 = sq_file(our_sq[j]), r2 = sq_rank(our_sq[j]) - 1;
                    if (r2 < 0 || r2 > 5) continue;
                    if (std::abs(f1 - f2) != 3) continue;
                    int lf = std::min(f1, f2);
                    int lr = (f1 < f2) ? r1 : r2, rr = (f1 < f2) ? r2 : r1;
                    if (lf >= 3) { lf = 4 - lf; std::swap(lr, rr); } // 0:ad/eh, 1:be/dg, 2:cf (wait: lf=2 cf is symmetric, keep 36 ok)
                    add_f(fv, L.off[41] + lf * 36 + lr * 6 + rr, sgn);
                }
            }
            for (int i = 0; i < our_n; ++i) {
                int f1 = sq_file(our_sq[i]), r1 = sq_rank(our_sq[i]) - 1;
                if (r1 < 0 || r1 > 5) continue;
                for (int j = 0; j < opp_n; ++j) {
                    int f2 = sq_file(opp_sq[j]), r2 = sq_rank(opp_sq[j]) - 1;
                    if (r2 < 0 || r2 > 5) continue;
                    if (std::abs(f1 - f2) != 3) continue;
                    int mf1 = f1, mf2 = f2;
                    if (mf1 >= 4) { mf1 = 7 - mf1; mf2 = 7 - mf2; }
                    // (0,3)->0, (1,4)->1, (2,5)->2, (3,0)->3, (3,6)->4
                    int fidx = (mf1 < 3) ? mf1 : (mf2 == 0 ? 3 : 4);
                    add_f(fv, L.off[41] + 108 + fidx * 36 + r1 * 6 + r2, sgn);
                }
            }
        }
    }

    // F44 PAWN_PAIRS_DF47 (561 Scores: df=4..7 exact mirrored files, 201 own-own + 360 own-opp)
    if (M & (1ULL << 44)) {
        static constexpr int o47_off[4] = {0, 4, 7, 9};
        static constexpr int o47_min[4] = {4, 5, 6, 7};
        for (int c = 0; c < 2; ++c) {
            float sgn = (c == 0) ? 1.0f : -1.0f;
            int opp = c ^ 1;
            int our_sq[8], our_n = 0, opp_sq[8], opp_n = 0;
            uint64_t p1 = b.bb[c][0], p2 = b.bb[opp][0];
            while (p1 && our_n < 8) our_sq[our_n++] = rel_sq(c, pop_lsb(p1));
            while (p2 && opp_n < 8) opp_sq[opp_n++] = rel_sq(c, pop_lsb(p2));
            for (int i = 0; i < our_n; ++i) {
                int f1 = sq_file(our_sq[i]), r1 = sq_rank(our_sq[i]) - 1;
                if (r1 < 0 || r1 > 5) continue;
                for (int j = i + 1; j < our_n; ++j) {
                    int f2 = sq_file(our_sq[j]), r2 = sq_rank(our_sq[j]) - 1;
                    if (r2 < 0 || r2 > 5) continue;
                    int df = std::abs(f1 - f2);
                    if (df < 4) continue;
                    int lf = std::min(f1, f2);
                    int lr = (f1 < f2) ? r1 : r2, rr = (f1 < f2) ? r2 : r1;
                    int sl = -1;
                    if (df == 4) { if (lf >= 2) { lf = 3 - lf; std::swap(lr, rr); } sl = lf * 36 + lr * 6 + rr; }
                    else if (df == 5) { if (lf == 2) { lf = 0; std::swap(lr, rr); } sl = 72 + lf * 36 + lr * 6 + rr; }
                    else if (df == 6) { if (lf == 1) { lf = 0; std::swap(lr, rr); } sl = 144 + lr * 6 + rr; }
                    else { int a = std::min(lr, rr), d = std::max(lr, rr); sl = 180 + a * (13 - a) / 2 + (d - a); }
                    add_f(fv, L.off[44] + sl, sgn);
                }
            }
            for (int i = 0; i < our_n; ++i) {
                int f1 = sq_file(our_sq[i]), r1 = sq_rank(our_sq[i]) - 1;
                if (r1 < 0 || r1 > 5) continue;
                for (int j = 0; j < opp_n; ++j) {
                    int f2 = sq_file(opp_sq[j]), r2 = sq_rank(opp_sq[j]) - 1;
                    if (r2 < 0 || r2 > 5) continue;
                    if (std::abs(f1 - f2) < 4) continue;
                    int mf1 = f1, mf2 = f2;
                    if (mf1 >= 4) { mf1 = 7 - mf1; mf2 = 7 - mf2; }
                    int fidx = o47_off[mf1] + (mf2 - o47_min[mf1]);
                    add_f(fv, L.off[44] + 201 + fidx * 36 + r1 * 6 + r2, sgn);
                }
            }
        }
    }

    // F42 KING_SQ_Q8 (256 Scores: 8 queen/phase buckets x 32 mirrored king squares, 0.000% extra NPS!)
    if (M & (1ULL << 42)) {
        int q8 = (smp.queens >= 2) ? (smp.u > 16 ? 0 : (smp.u > 12 ? 1 : 2))
               : (smp.queens == 1 ? 3 : (smp.u >= 10 ? 4 : (smp.u >= 6 ? 5 : (smp.u >= 2 ? 6 : 7))));
        for (int c = 0; c < 2; ++c) {
            float sgn = (c == 0) ? 1.0f : -1.0f;
            int rk = rksq[c];
            int rf = sq_file(rk), rr = sq_rank(rk);
            int ef = (rf < 4) ? rf : (7 - rf);
            add_f(fv, L.off[42] + q8 * 32 + rr * 4 + ef, sgn);
        }
    }

    // F37 PAWN_MACRO_48 (48 Scores: pure pawn-only macro features cached in Pawns::Entry::scores[c], 0B Entry bloat!)
    if (M & (1ULL << 37)) {
        for (int c = 0; c < 2; ++c) {
            float sgn = (c == 0) ? 1.0f : -1.0f;
            int opp = c ^ 1;
            uint64_t op = b.bb[c][0], tp = b.bb[opp][0];
            // Normalize op to White POV (flip rank for Black) so square tests are color-independent!
            auto rel_bb = [&](uint64_t bb) -> uint64_t {
                if (c == 0) return bb;
                return __builtin_bswap64(bb);
            };
            uint64_t rop = rel_bb(op), rtp = rel_bb(tp);
            int fileMaskO = 0, fileMaskT = 0;
            for (int f = 0; f < 8; ++f) {
                uint64_t fm = 0x0101010101010101ULL << f;
                if (rop & fm) fileMaskO |= (1 << f);
                if (rtp & fm) fileMaskT |= (1 << f);
            }
            int islands = __builtin_popcount(fileMaskO & ~(fileMaskO << 1));
            if (islands >= 1 && islands <= 5) add_f(fv, L.off[37] + (islands - 1), sgn);
            int semiOpen = __builtin_popcount((~fileMaskO) & fileMaskT & 0xFF);
            add_f(fv, L.off[37] + 5 + std::min(semiOpen, 7), sgn);
            int our_q = popcount64(rop & 0x0F0F0F0F0F0F0F0FULL);
            int our_k = popcount64(rop & 0xF0F0F0F0F0F0F0F0ULL);
            int thr_q = popcount64(rtp & 0x0F0F0F0F0F0F0F0FULL);
            int thr_k = popcount64(rtp & 0xF0F0F0F0F0F0F0F0ULL);
            add_f(fv, L.off[37] + 13 + std::min(our_q, 4), sgn);
            if (our_q > 0 && our_k > 0) add_f(fv, L.off[37] + 18, sgn);
            if ((our_q > 0) != (our_k > 0)) add_f(fv, L.off[37] + 19, sgn);
            if (our_q > thr_q) add_f(fv, L.off[37] + 20, sgn);
            if (our_k > thr_k) add_f(fv, L.off[37] + 21, sgn);
            int mq = our_q - thr_q;
            if (mq >= 1) add_f(fv, L.off[37] + 22 + std::min(mq - 1, 2), sgn);
            int mkv = our_k - thr_k;
            if (mkv >= 1) add_f(fv, L.off[37] + 25 + std::min(mkv - 1, 2), sgn);
            auto has = [&](int sq) -> bool { return (rop & (1ULL << sq)) != 0; };
            // 3-pawn GM shells & center formations (sq = rank*8 + file, White POV: a2=8..h2=15, a3=16..h3=23, a4=24..h4=31, a5=32..h5=39)
            if (has(13) && has(22) && has(15)) add_f(fv, L.off[37] + 28, sgn); // f2+g3+h2
            if (has(8)  && has(17) && has(10)) add_f(fv, L.off[37] + 29, sgn); // a2+b3+c2
            if (has(13) && has(14) && has(15)) add_f(fv, L.off[37] + 30, sgn); // f2+g2+h2
            if (has(8)  && has(9)  && has(10)) add_f(fv, L.off[37] + 31, sgn); // a2+b2+c2
            if (has(27) && has(28)) add_f(fv, L.off[37] + 32, sgn); // d4+e4 duo
            if (has(26) && has(28)) add_f(fv, L.off[37] + 33, sgn); // c4+e4 Maroczy
            if (has(26) && has(27)) add_f(fv, L.off[37] + 34, sgn); // c4+d4
            if (has(26) && has(27) && !(fileMaskO & 2) && !(fileMaskO & 16)) add_f(fv, L.off[37] + 35, sgn); // hanging c4+d4
            if (!(fileMaskO & 8) && (fileMaskT & 8)) add_f(fv, L.off[37] + 36, sgn); // d semi-open
            if (!(fileMaskO & 16) && (fileMaskT & 16)) add_f(fv, L.off[37] + 37, sgn); // e semi-open
            if (has(36) && has(27)) add_f(fv, L.off[37] + 38, sgn); // e5+d4 chain
            if (has(35) && has(28)) add_f(fv, L.off[37] + 39, sgn); // d5+e4 chain
            if (has(35) && has(26)) add_f(fv, L.off[37] + 40, sgn); // d5+c4 chain
            if (has(34) && has(27)) add_f(fv, L.off[37] + 41, sgn); // c5+d4 chain
            // Unopposed wing pawns (a-c vs f-h)
            if ((fileMaskT & 0x07) == 0) {
                int n = popcount64(rop & 0x0707070707070707ULL);
                if (n >= 1) add_f(fv, L.off[37] + 42 + std::min(n - 1, 2), sgn);
            }
            if ((fileMaskT & 0xE0) == 0) {
                int n = popcount64(rop & 0xE0E0E0E0E0E0E0E0ULL);
                if (n >= 1) add_f(fv, L.off[37] + 45 + std::min(n - 1, 2), sgn);
            }
        }
    }

    // F7 SHELTER_2D (147 Scores: 3 files x 7 ourRank x 7 theirRank, cached in Pawns::Entry)
    if (M & (1u << 7)) {
        for (int c = 0; c < 2; ++c) {
            float sgn = (c == 0) ? 1.0f : -1.0f;
            int ourR[3], theirR[3];
            extract_shelter_ranks(b, c, ourR, theirR);
            for (int fi = 0; fi < 3; ++fi) {
                int sl = fi * 49 + ourR[fi] * 7 + theirR[fi];
                add_f(fv, L.off[7] + sl, sgn);
            }
        }
    }
    // F30 SHELTER_2D_QSPLIT (294 Scores: 2 opp_has_queen x 3 files x 7 x 7, cached in Pawns::Entry::kingExtra[c][oppQ]!)
    if (M & (1u << 30)) {
        for (int c = 0; c < 2; ++c) {
            float sgn = (c == 0) ? 1.0f : -1.0f;
            int opp = c ^ 1;
            int ourR[3], theirR[3];
            extract_shelter_ranks(b, c, ourR, theirR);
            int qoff = smp.q_side[opp] * 147;
            for (int fi = 0; fi < 3; ++fi)
                add_f(fv, L.off[30] + qoff + fi * 49 + ourR[fi] * 7 + theirR[fi], sgn);
        }
    }
    // F31 R2_CLASSIC_40 (40 Scores) or F19 R2_POS_34 (34 pure positional Scores, ZERO material-count slots!)
    if (M & ((1u << 31) | (1u << 19))) {
        const int r2o = (M & (1u << 31)) ? L.off[31] : L.off[19];
        const bool do_r2_mat = (M & (1u << 31)) != 0;
        constexpr uint64_t LightSqs = 0x55AA55AA55AA55AAULL;
        constexpr uint64_t DarkSqs  = 0xAA55AA55AA55AA55ULL;
        uint64_t fmasks[8];
        for (int f = 0; f < 8; ++f) fmasks[f] = 0x0101010101010101ULL << f;
        int np_tot = popcount64(b.bb[0][0]) + popcount64(b.bb[1][0]);
        for (int c = 0; c < 2; ++c) {
            float sgn = (c == 0) ? 1.0f : -1.0f;
            int opp = c ^ 1;
            uint64_t myP = b.bb[c][0], opP = b.bb[opp][0];
            // 0..4: PawnIslands (1..5)
            int isl = 0; bool in_isl = false;
            uint8_t myF = 0, opF = 0;
            for (int f = 0; f < 8; ++f) {
                bool h = (myP & fmasks[f]) != 0;
                if (h) myF |= (1u << f);
                if (opP & fmasks[f]) opF |= (1u << f);
                if (h && !in_isl) { isl++; in_isl = true; }
                else if (!h) in_isl = false;
            }
            if (isl >= 1 && isl <= 5) add_f(fv, r2o + (isl - 1), sgn);
            uint64_t passBB = 0, tmp = myP;
            while (tmp) {
                int s = pop_lsb(tmp);
                int f = s & 7, r = s >> 3;
                uint64_t ahead_ranks = (c == 0) ? (~0ULL << ((r + 1) * 8)) : (r > 0 ? ((1ULL << (r * 8)) - 1ULL) : 0ULL);
                uint64_t span = fmasks[f] | (f > 0 ? fmasks[f - 1] : 0ULL) | (f < 7 ? fmasks[f + 1] : 0ULL);
                if (!(opP & span & ahead_ranks)) passBB |= (1ULL << s);
            }
            uint64_t myPAtk = (c == 0)
                ? (((myP & ~fmasks[0]) << 7) | ((myP & ~fmasks[7]) << 9))
                : (((myP & ~fmasks[0]) >> 9) | ((myP & ~fmasks[7]) >> 7));
            int out_pass = 0;
            tmp = passBB;
            while (tmp) {
                int s = pop_lsb(tmp);
                int f = s & 7, r = s >> 3;
                int rr = rel_sq(c, s) >> 3;
                if (rr >= 1 && rr <= 6) {
                    uint64_t adjF = (f > 0 ? fmasks[f - 1] : 0ULL) | (f < 7 ? fmasks[f + 1] : 0ULL);
                    if (passBB & adjF) add_f(fv, r2o + 5 + (rr - 1), sgn);
                    if (myPAtk & (1ULL << s)) add_f(fv, r2o + 11 + (rr - 1), sgn);
                }
                if ((f <= 1 && !(opF & 0x07)) || (f >= 6 && !(opF & 0xE0))) out_pass++;
                uint64_t behind_ranks = (c == 0) ? (r > 0 ? ((1ULL << (r * 8)) - 1ULL) : 0ULL) : (~0ULL << ((r + 1) * 8));
                uint64_t behind = fmasks[f] & behind_ranks;
                if (behind & b.bb[c][3])   add_f(fv, r2o + 27, sgn);
                if (behind & b.bb[opp][3]) add_f(fv, r2o + 28, -sgn);
                int blk_sq = (c == 0) ? (s + 8) : (s - 8);
                if (blk_sq >= 0 && blk_sq < 64 && (b.bb[opp][1] & (1ULL << blk_sq)))
                    add_f(fv, r2o + 33, -sgn);
            }
            if (out_pass) add_f(fv, r2o + 17 + (smp.queens > 0 ? 1 : 0), sgn * float(out_pass));
            int ekf = b.ksq[opp] & 7;
            int myWing = popcount64(myP & (ekf >= 4 ? (fmasks[0]|fmasks[1]|fmasks[2]) : (fmasks[5]|fmasks[6]|fmasks[7])));
            int opWing = popcount64(opP & (ekf >= 4 ? (fmasks[0]|fmasks[1]|fmasks[2]) : (fmasks[5]|fmasks[6]|fmasks[7])));
            if (myWing > opWing) add_f(fv, r2o + 19, sgn);
            // 20..22: Castling rights x oppHasQ
            int canOO  = (c == 0) ? ((b.castling & 1) != 0) : ((b.castling & 4) != 0);
            int canOOO = (c == 0) ? ((b.castling & 2) != 0) : ((b.castling & 8) != 0);
            if (smp.q_side[opp]) {
                if (canOO)  add_f(fv, r2o + 20, sgn);
                if (canOOO) add_f(fv, r2o + 21, sgn);
                int rksq = rel_sq(c, b.ksq[c]);
                if (!canOO && !canOOO && (rksq >> 3) == 0 && (rksq & 7) >= 3 && (rksq & 7) <= 5)
                    add_f(fv, r2o + 22, sgn);
            }
            // 23..26: Rook/Queen on open/semi-open file on or adjacent to enemy king
            uint64_t kfile = fmasks[ekf];
            uint64_t kadj  = (ekf > 0 ? fmasks[ekf - 1] : 0ULL) | (ekf < 7 ? fmasks[ekf + 1] : 0ULL);
            uint64_t semiOwn = 0;
            for (int f = 0; f < 8; ++f) if (!(myF & (1u << f))) semiOwn |= fmasks[f];
            if (b.bb[c][3] & kfile & semiOwn) add_f(fv, r2o + 23, sgn);
            if (b.bb[c][3] & kadj  & semiOwn) add_f(fv, r2o + 24, sgn);
            if (b.bb[c][4] & kfile & semiOwn) add_f(fv, r2o + 25, sgn);
            if (b.bb[c][4] & kadj  & semiOwn) add_f(fv, r2o + 26, sgn);
            uint64_t r7 = (c == 0) ? (0xFFULL << 48) : (0xFFULL << 8);
            uint64_t r8 = (c == 0) ? (0xFFULL << 56) : 0xFFULL;
            if ((b.bb[c][3] & r7) && ((b.bb[opp][5] & r8) || (opP & r7)))
                add_f(fv, r2o + 29, sgn * float(popcount64(b.bb[c][3] & r7)));
            if (popcount64(b.bb[c][3]) >= 2) {
                for (int f = 0; f < 8; ++f)
                    if (popcount64(b.bb[c][3] & fmasks[f]) >= 2 && !(myF & (1u << f)))
                        add_f(fv, r2o + 30, sgn);
            }
            if (popcount64(b.bb[c][2]) == 1) {
                uint64_t cmask = (b.bb[c][2] & LightSqs) ? LightSqs : DarkSqs;
                add_f(fv, r2o + 31, sgn * float(popcount64(myP & cmask) - 3) * 0.25f);
                add_f(fv, r2o + 32, sgn * float(popcount64(opP & cmask) - 3) * 0.25f);
            }
            if (do_r2_mat) {
                int nN = popcount64(b.bb[c][1]), nB = popcount64(b.bb[c][2]);
                int nR = popcount64(b.bb[c][3]), nQ = popcount64(b.bb[c][4]);
                int oN = popcount64(b.bb[opp][1]), oB = popcount64(b.bb[opp][2]);
                int oR = popcount64(b.bb[opp][3]), oQ = popcount64(b.bb[opp][4]);
                if (nB >= 2) add_f(fv, r2o + 34, sgn * float(10 - np_tot) / 8.0f);
                add_f(fv, r2o + 35, sgn * float(nN - nB) * float(np_tot - 10) / 8.0f);
                if (nQ > 0) add_f(fv, r2o + 36, sgn * float((nN > 0) - (nB > 0)));
                if (nR > 0) add_f(fv, r2o + 37, sgn * float((nB > 0) - (nN > 0)));
                if (nR >= 2 && nQ == 0 && oQ >= 1) add_f(fv, r2o + 38, sgn);
                if ((nN + nB >= oN + oB + 2) && (nR < oR)) add_f(fv, r2o + 39, sgn);
            }
        }
    }

    // F10 MAT_IMB (41 Scores: 5 piece values + 21 quadOurs + 15 quadTheirs)
    if (M & (1u << 10)) {
        int pc[2][6];
        for (int c = 0; c < 2; ++c) {
            pc[c][0] = popcount64(b.bb[c][2]) > 1 ? 1 : 0; // bishop pair
            pc[c][1] = popcount64(b.bb[c][0]); // pawn
            pc[c][2] = popcount64(b.bb[c][1]); // knight
            pc[c][3] = popcount64(b.bb[c][2]); // bishop
            pc[c][4] = popcount64(b.bb[c][3]); // rook
            pc[c][5] = popcount64(b.bb[c][4]); // queen
        }
        // 5 linear piece counts (P, N, B, R, Q)
        for (int pt = 1; pt <= 5; ++pt) {
            float d = float(pc[0][pt] - pc[1][pt]);
            if (d != 0.0f) add_f(fv, L.off[10] + (pt - 1), d);
        }
        // 21 QuadraticOurs + 15 QuadraticTheirs (scaled by 1/16 like material.cpp:223!)
        int q_idx = 5;
        for (int pt1 = 0; pt1 <= 5; ++pt1) {
            for (int pt2 = 0; pt2 <= pt1; ++pt2) {
                float d = float(pc[0][pt1] * pc[0][pt2] - pc[1][pt1] * pc[1][pt2]) / 16.0f;
                if (d != 0.0f) add_f(fv, L.off[10] + q_idx, d);
                q_idx++;
            }
        }
        for (int pt1 = 1; pt1 <= 5; ++pt1) {
            for (int pt2 = 0; pt2 < pt1; ++pt2) {
                float d = float(pc[0][pt1] * pc[1][pt2] - pc[1][pt1] * pc[0][pt2]) / 16.0f;
                if (d != 0.0f) add_f(fv, L.off[10] + q_idx, d);
                q_idx++;
            }
        }
    }

    // F11 KK_CASTLE (152 Scores: KK relative 8x15=120 + ownZone x oppZone x sameFlank 32)
    if (M & (1u << 11)) {
        int same_flank = (kflip[0] == kflip[1]) ? 1 : 0;
        for (int c = 0; c < 2; ++c) {
            float sgn = (c == 0) ? 1.0f : -1.0f;
            int opp = c ^ 1;
            int ok = rksq[c];
            int ek = rel_sq(c, b.ksq[opp]);
            int df = std::abs(sq_file(ok) - sq_file(ek)); // 0..7
            int dr = sq_rank(ek) - sq_rank(ok) + 7;       // 0..14
            add_f(fv, L.off[11] + df * 15 + dr, sgn);
            // Zone x Zone x sameFlank (4 x 4 x 2 = 32)
            add_f(fv, L.off[11] + 120 + (kz4[c] * 4 + kz4[opp]) * 2 + same_flank, sgn);
        }
    }

    // F12 KING_SQ_Q (128 Scores: king 32 edge-mirrored squares x 4 queen/phase buckets)
    if (M & (1u << 12)) {
        int qbk = (smp.queens >= 2) ? 0 : (smp.queens == 1 ? 1 : (smp.u >= 6 ? 2 : 3));
        for (int c = 0; c < 2; ++c) {
            float sgn = (c == 0) ? 1.0f : -1.0f;
            int r = sq_rank(rksq[c]);
            int ef = edge_dist(sq_file(rksq[c]));
            add_f(fv, L.off[12] + qbk * 32 + r * 4 + ef, sgn);
        }
    }

    // F13 FAST_STRAT (64 Scores: high-leverage zero/tiny-cost strategic concepts)
    if (M & (1u << 13)) {
        int same_flank = (kflip[0] == kflip[1]) ? 1 : 0;
        int tot_pawns = popcount64(b.bb[0][0] | b.bb[1][0]);
        for (int c = 0; c < 2; ++c) {
            float sgn = (c == 0) ? 1.0f : -1.0f;
            int opp = c ^ 1;
            uint64_t ourP = b.bb[c][0], theirP = b.bb[opp][0];
            // 0..2: Rook aligned with enemy king file (|df|==0,1,2) on open/semi-open file (6 slots: open/semi x 3)
            int ekf = sq_file(b.ksq[opp]);
            uint64_t rks = b.bb[c][3];
            while (rks) {
                int s = pop_lsb(rks);
                int rf = sq_file(s);
                int df = std::abs(rf - ekf);
                if (df <= 2) {
                    uint64_t fm = 0x0101010101010101ULL << rf;
                    bool no_our_p = !(ourP & fm);
                    bool no_their_p = !(theirP & fm);
                    if (no_our_p) {
                        add_f(fv, L.off[13] + (no_their_p ? 3 : 0) + df, sgn);
                    }
                }
                // 6..7: Rook on 7th rank (with enemy king on 8th or enemy pawns on 7th)
                int rr = sq_rank(rel_sq(c, s));
                if (rr == 6) {
                    bool ek8 = (sq_rank(rel_sq(c, b.ksq[opp])) == 7);
                    add_f(fv, L.off[13] + 6 + (ek8 ? 1 : 0), sgn);
                }
            }
            // 8..11: Queen on same/adj file as enemy king, or enemy king queenless vs queen
            uint64_t qs = b.bb[c][4];
            while (qs) {
                int s = pop_lsb(qs);
                int df = std::abs(sq_file(s) - ekf);
                int dr = std::abs(sq_rank(s) - sq_rank(b.ksq[opp]));
                int dist = std::max(df, dr);
                if (dist <= 3) add_f(fv, L.off[13] + 8 + std::min(dist, 3), sgn);
            }
            // 12..19: Opposite-side castling pawn advance toward enemy king flank (rank 3..6 x own/enemy wing)
            if (!same_flank && smp.queens > 0) {
                uint64_t ek_wing = (ekf >= 4) ? 0xE0E0E0E0E0E0E0E0ULL : 0x0707070707070707ULL;
                uint64_t storm = ourP & ek_wing;
                while (storm) {
                    int s = pop_lsb(storm);
                    int rr = sq_rank(rel_sq(c, s));
                    if (rr >= 2 && rr <= 5) add_f(fv, L.off[13] + 12 + (rr - 2), sgn);
                }
                // Piece count near enemy king flank in opposite-side castling
                int atk_pcs = popcount64((b.bb[c][1] | b.bb[c][2] | b.bb[c][3] | b.bb[c][4]) & ek_wing);
                add_f(fv, L.off[13] + 16, sgn * float(atk_pcs));
            }
            // 20..27: Bishop pair x total pawn count bucket (0..3, 4..7, 8..11, 12..16) & opposite-color bishops
            int nb = popcount64(b.bb[c][2]);
            int pbin = std::min(tot_pawns / 4, 3);
            if (nb >= 2) add_f(fv, L.off[13] + 20 + pbin, sgn);
            // 24..27: Knight count x total pawn count bucket
            int nn = popcount64(b.bb[c][1]);
            if (nn > 0) add_f(fv, L.off[13] + 24 + pbin, sgn * float(nn));
            // 28..35: Bishop same-color vs opposite-color own & enemy pawns
            const uint64_t DARK_SQ = 0xAA55AA55AA55AA55ULL;
            uint64_t bs = b.bb[c][2];
            while (bs) {
                int s = pop_lsb(bs);
                bool is_dark = (DARK_SQ >> s) & 1ULL;
                uint64_t color_mask = is_dark ? DARK_SQ : ~DARK_SQ;
                add_f(fv, L.off[13] + 28, sgn * float(popcount64(ourP & color_mask)) * 0.25f);
                add_f(fv, L.off[13] + 29, sgn * float(popcount64(theirP & color_mask)) * 0.25f);
            }
            // 36..43: Pawn island count, flank pawn presence (queenside vs kingside majority), no-pawn flag
            uint8_t file_occ = 0;
            for (int f = 0; f < 8; ++f) if (ourP & (0x0101010101010101ULL << f)) file_occ |= (1 << f);
            int islands = popcount64(file_occ & ~(file_occ << 1));
            add_f(fv, L.off[13] + 36, sgn * float(islands));
            if (ourP == 0) add_f(fv, L.off[13] + 37, sgn);
            int q_pawns = popcount64(ourP & 0x0F0F0F0F0F0F0F0FULL);
            int k_pawns = popcount64(ourP & 0xF0F0F0F0F0F0F0F0ULL);
            int opp_q_pawns = popcount64(theirP & 0x0F0F0F0F0F0F0F0FULL);
            int opp_k_pawns = popcount64(theirP & 0xF0F0F0F0F0F0F0F0ULL);
            if (q_pawns > opp_q_pawns && k_pawns < opp_k_pawns) add_f(fv, L.off[13] + 38, sgn); // split majorities
            // 40..47: Connected rooks on same rank/file, bishop+knight synergy, queen+knight vs queen+bishop
            if (popcount64(b.bb[c][4]) == 1) {
                add_f(fv, L.off[13] + 40, sgn * float(nn));
                add_f(fv, L.off[13] + 41, sgn * float(nb));
            }
            if (popcount64(b.bb[c][3]) == 2) add_f(fv, L.off[13] + 42, sgn);
            // 44..47: Same-color king distance to center (for endgame/queenless)
            int kr = sq_rank(rksq[c]), kf = sq_file(rksq[c]);
            int cdist = std::max(std::abs(2 * kf - 7), std::abs(2 * kr - 7));
            add_f(fv, L.off[13] + 44 + (qless ? 1 : 0), sgn * float(cdist) * 0.25f);
            // 48..55: Piece count advantage x total pieces (simplification/trade scaling)
            int n_min_us = nn + nb, n_maj_us = popcount64(b.bb[c][3]) + 2 * popcount64(b.bb[c][4]);
            add_f(fv, L.off[13] + 48, sgn * float(n_min_us) * float(smp.u) / 24.0f);
            add_f(fv, L.off[13] + 49, sgn * float(n_maj_us) * float(smp.u) / 24.0f);
        }
    }

    // F15 EXISTING_TABLES (206 Scores: Mobility Q/noQ 132 + PieceBonuses 20 + Passed 12 + Threats 22 + PawnStruct 20, 0% NPS!)
    if (M & (1u << 15)) {
        for (int k = 0; k < 206; ++k) {
            if (smp.cfeats[k] != 0) add_f(fv, L.off[15] + k, float(smp.cfeats[k]));
        }
    }
    // F26 EXIST_NOTHR (206 Scores: same layout as F15, skipping Threats 164..185 so SF16 threats stay untouched!)
    if (M & (1u << 26)) {
        for (int k = 0; k < 206; ++k) {
            if (k >= 164 && k <= 185) continue;
            if (smp.cfeats[k] != 0) add_f(fv, L.off[26] + k, float(smp.cfeats[k]));
        }
    }
    // F16 ATK_HARMONY (24 Scores: Undef/PawnDef/Pinned/CenterAtk/EnemyHalfAtk/KingRingAtk x N,B,R,Q)
    if (M & (1u << 16)) {
        for (int k = 0; k < 24; ++k) {
            if (smp.cfeats[206 + k] != 0) add_f(fv, L.off[16] + k, float(smp.cfeats[206 + k]));
        }
    }

    // F17 MAT_QUAD_ONLY (36 Scores: 21 QuadraticOurs + 15 QuadraticTheirs ONLY, zero linear piece-value shift!)
    if (M & (1u << 17)) {
        int pc[2][6];
        for (int c = 0; c < 2; ++c) {
            pc[c][0] = popcount64(b.bb[c][2]) > 1 ? 1 : 0;
            pc[c][1] = popcount64(b.bb[c][0]);
            pc[c][2] = popcount64(b.bb[c][1]);
            pc[c][3] = popcount64(b.bb[c][2]);
            pc[c][4] = popcount64(b.bb[c][3]);
            pc[c][5] = popcount64(b.bb[c][4]);
        }
        int qi = 0;
        for (int pt1 = 0; pt1 <= 5; ++pt1)
            for (int pt2 = 0; pt2 <= pt1; ++pt2) {
                float d = float(pc[0][pt1] * pc[0][pt2] - pc[1][pt1] * pc[1][pt2]) / 16.0f;
                if (d != 0.0f) add_f(fv, L.off[17] + qi, d);
                qi++;
            }
        for (int pt1 = 1; pt1 <= 5; ++pt1)
            for (int pt2 = 0; pt2 < pt1; ++pt2) {
                float d = float(pc[0][pt1] * pc[1][pt2] - pc[1][pt1] * pc[0][pt2]) / 16.0f;
                if (d != 0.0f) add_f(fv, L.off[17] + qi, d);
                qi++;
            }
    }

    // F18 XRAY_NONLIN (112 Scores: Full KingTropism 64 + NonLinear KBoxCombo 24 + OppCastleStorm 24; <0.3% NPS, 0 Pawns::Entry bloat!)
    if (M & (1u << 18)) {
        const int o = L.off[18];
        bool same_flank = (kflip[0] == kflip[1]);
        for (int c = 0; c < 2; ++c) {
            float sgn = (c == 0) ? 1.0f : -1.0f;
            int opp = c ^ 1;
            int oks = b.ksq[c], eks = b.ksq[opp];
            int okf = oks & 7, okr = oks >> 3;
            int ekf = eks & 7, ekr = eks >> 3;
            // 0..63: Full Chebyshev King Tropism for N,B,R,Q to own king (0..31) & enemy king (32..63)
            int q_near = 0, r_near = 0, m_near = 0;
            for (int pt = 1; pt <= 4; ++pt) {
                uint64_t bb = b.bb[c][pt];
                while (bb) {
                    int s = pop_lsb(bb);
                    int f = s & 7, r = s >> 3;
                    int d_own = std::max(std::abs(f - okf), std::abs(r - okr));
                    int d_opp = std::max(std::abs(f - ekf), std::abs(r - ekr));
                    add_f(fv, o + (pt - 1) * 8 + d_own, sgn);
                    add_f(fv, o + 32 + (pt - 1) * 8 + d_opp, sgn);
                    if (d_opp <= 2) {
                        if (pt == 4) q_near = 1;
                        else if (pt == 3) r_near++;
                        else m_near++;
                    }
                }
            }
            // 64..87: Non-linear Multi-Piece Attacker Synergy inside Enemy King 5x5 Box (hasQ x min(nR,2) x min(nMin,3) = 24)
            int combo = (q_near * 3 + std::min(r_near, 2)) * 4 + std::min(m_near, 3);
            if (combo > 0) add_f(fv, o + 64 + combo, sgn);
            // 88..111: Opposite-side castling pawn storm + wing attack when we have Queen (24 Scores)
            if (!same_flank && smp.q_side[c]) {
                uint64_t myP = b.bb[c][0], opP = b.bb[opp][0];
                int ek_edge = (ekf >= 4) ? 1 : 0; // enemy king on kingside (f-h) vs queenside (a-c)
                uint64_t wing_bb = ek_edge ? 0xE0E0E0E0E0E0E0E0ULL : 0x0707070707070707ULL;
                uint64_t storm = myP & wing_bb;
                while (storm) {
                    int s = pop_lsb(storm);
                    int rr = rel_sq(c, s) >> 3;
                    if (rr >= 2 && rr <= 5) {
                        int ef = ek_edge ? (7 - (s & 7)) : (s & 7); // 0=outer edge, 1=knight file, 2=bishop file
                        add_f(fv, o + 88 + ef * 4 + (rr - 2), sgn); // 88..99 (12 Scores)
                    }
                }
                // 100..107: attacking pieces on enemy king wing (0..3 -> 4 slots x (r_near+q_near>0))
                int wing_pcs = std::min(popcount64((b.bb[c][1] | b.bb[c][2] | b.bb[c][3] | b.bb[c][4]) & wing_bb), 3);
                add_f(fv, o + 100 + wing_pcs, sgn);
                // 104..107: enemy shelter open files on enemy king wing (0..3)
                int open_f = 0;
                for (int df = 0; df < 3; ++df) {
                    int ff = ek_edge ? (7 - df) : df;
                    if (!(opP & (0x0101010101010101ULL << ff))) open_f++;
                }
                add_f(fv, o + 104 + open_f, sgn);
                // 108..111: storming pawn count x open_f interaction
                int sp_cnt = std::min(popcount64(myP & wing_bb), 3);
                if (open_f >= 1) add_f(fv, o + 108 + sp_cnt, sgn);
            }
        }
    }
    // (F19 is now R2_POS_34 and F22 is now KPSQ_8Z, handled above!)

    // F14 TERM_CAL (16 Scores: linear rescaling of SF16's 16 existing subterms, divided by 100)
    if (M & (1u << 14)) {
        for (int t = 0; t < 16; ++t) {
            // Note: terms[2*t] is MG, terms[2*t+1] is EG. Here we scale the term proportionally!
            // Store separately via a special convention in training loop (handled outside generic MG/EG)
            // Actually approximate with MG+EG average here or use exact terms[2*t]/100 in MG and terms[2*t+1]/100 in EG!
            // We'll put index -(t+1) or handle cleanly below. Let's encode as normal MG-only/EG-only via two separate passes?
            // Simpler: use average (mg+eg)/200 as a proxy? NO — exact is easy: see train loop!
            float v_mg = float(smp.terms[2 * t]) * 0.01f;
            float v_eg = float(smp.terms[2 * t + 1]) * 0.01f;
            if (v_mg != 0.0f || v_eg != 0.0f) {
                add_f(fv, L.off[14] + t, 0.5f * (v_mg + v_eg));
            }
        }
    }
}

struct Metrics {
    double kl_all;
    double kl_close;
    double kl_game;
    double r_d9_all;
    double r_d9_close;
    double r_game_close;
    double std_ratio_close; // std(v_new) / std(v_old) in close band
};

static double pearson(const std::vector<double>& a, const std::vector<double>& b) {
    size_t n = a.size();
    double ma = 0, mb = 0;
    for (size_t i = 0; i < n; ++i) { ma += a[i]; mb += b[i]; }
    ma /= n; mb /= n;
    double num = 0, da = 0, db = 0;
    for (size_t i = 0; i < n; ++i) {
        double xa = a[i] - ma, xb = b[i] - mb;
        num += xa * xb; da += xa * xa; db += xb * xb;
    }
    return (da > 0 && db > 0) ? num / std::sqrt(da * db) : 0.0;
}

static Metrics evaluate_val(
    const std::vector<Sample>& data,
    const std::vector<int>& val_d9_ids,
    const Layout& L,
    const std::vector<float>& w_mg_vec,
    const std::vector<float>& w_eg_vec,
    bool quantize_int,
    double scale = 1.0
) {
    std::vector<float> qmg(w_mg_vec.size()), qeg(w_eg_vec.size());
    for (size_t i = 0; i < w_mg_vec.size(); ++i) {
        double a = w_mg_vec[i] * scale;
        double b = w_eg_vec[i] * scale;
        qmg[i] = quantize_int ? float(std::llround(a)) : float(a);
        qeg[i] = quantize_int ? float(std::llround(b)) : float(b);
    }

    double ll_all = 0, ent_all = 0, ll_close = 0, ent_close = 0, ll_game = 0, ent_game = 0;
    int n_all = 0, n_close = 0;
    std::vector<double> pred_all, d9_all, pred_c, d9_c, z_c, base_c;
    pred_all.reserve(val_d9_ids.size());
    d9_all.reserve(val_d9_ids.size());
    std::vector<FeatEntry> fv;
    fv.reserve(256);

    for (int id : val_d9_ids) {
        const Sample& s = data[id];
        double d_mg = 0.0, d_eg = 0.0;
        if (L.total_scores > 0) {
            extract_features(s, L, fv);
            for (const auto& e : fv) {
                d_mg += qmg[e.idx] * e.val;
                d_eg += qeg[e.idx] * e.val;
            }
        }
        double v = s.v16_nt_w + s.w_mg * d_mg + s.w_eg * d_eg;
        double z = std::clamp(K_SF16 * v, -20.0, 20.0);
        double p = 1.0 / (1.0 + std::exp(-z));
        double y = s.y_d9;
        double yg = s.y_game;
        ll_all += -(y * std::log(p + 1e-12) + (1.0 - y) * std::log(1.0 - p + 1e-12));
        ent_all += -(y * std::log(y + 1e-12) + (1.0 - y) * std::log(1.0 - y + 1e-12));
        ll_game += -(yg * std::log(p + 1e-12) + (1.0 - yg) * std::log(1.0 - p + 1e-12));
        ent_game += -(yg * std::log(yg + 1e-12) + (1.0 - yg) * std::log(1.0 - yg + 1e-12));
        pred_all.push_back(v);
        d9_all.push_back(s.cp19_d9);
        n_all++;

        if (std::abs(s.v16_nt_w) <= 250.0f) {
            ll_close += -(y * std::log(p + 1e-12) + (1.0 - y) * std::log(1.0 - p + 1e-12));
            ent_close += -(y * std::log(y + 1e-12) + (1.0 - y) * std::log(1.0 - y + 1e-12));
            pred_c.push_back(v);
            d9_c.push_back(s.cp19_d9);
            z_c.push_back(yg);
            base_c.push_back(s.v16_nt_w);
            n_close++;
        }
    }

    auto calc_std = [](const std::vector<double>& x) {
        double m = 0, v = 0;
        for (double a : x) m += a;
        m /= x.size();
        for (double a : x) v += (a - m) * (a - m);
        return std::sqrt(v / x.size());
    };

    Metrics m{};
    m.kl_all = (ll_all - ent_all) / n_all;
    m.kl_close = (ll_close - ent_close) / n_close;
    m.kl_game = (ll_game - ent_game) / n_all;
    m.r_d9_all = pearson(pred_all, d9_all);
    m.r_d9_close = pearson(pred_c, d9_c);
    m.r_game_close = pearson(pred_c, z_c);
    m.std_ratio_close = calc_std(pred_c) / calc_std(base_c);
    return m;
}

int main(int argc, char** argv) {
    // Usage: train_tables <mask_hex_or_dec> <mode: hybrid|d9|quiet|q_d9> <l2> <epochs> [out_weights.bin] [drop_mask] [zeromean_flag]
    if (argc < 5) {
        std::cerr << "Usage: train_tables <mask> <mode:hybrid|d9|quiet|q_d9> <l2> <epochs> [out_weights.bin] [drop_mask] [zeromean]\n";
        return 1;
    }
    uint64_t mask = (uint64_t)std::strtoull(argv[1], nullptr, 0);
    std::string mode = argv[2];
    double l2 = std::atof(argv[3]);
    int epochs = std::atoi(argv[4]);
    std::string out_path = (argc > 5 && std::string(argv[5]) != "-") ? argv[5] : "";
    uint32_t drop_mask = (argc > 6) ? (uint32_t)std::strtoul(argv[6], nullptr, 0) : 0u;
    int zero_mean = (argc > 7) ? std::atoi(argv[7]) : 0;
    std::string prefix = (argc > 8) ? argv[8] : "analysis/corpus";

    // Load data
    std::ifstream ff(prefix + ".fens");
    std::ifstream mf(prefix + "_meta.tsv");
    std::ifstream f16(prefix + "_sf16.bin", std::ios::binary);
    std::ifstream f19(prefix + "_sf19.bin", std::ios::binary);
    std::ifstream fd9(prefix + "_d9.bin", std::ios::binary);
    std::ifstream fcf(prefix + "_cfeats.bin", std::ios::binary);
    std::ifstream fw3(prefix + "_w3coord.bin", std::ios::binary);
    if (!ff || !mf || !f16 || !f19 || !fd9) {
        std::cerr << "Missing corpus files in analysis/\n";
        return 1;
    }

    std::vector<std::string> fens;
    std::string line;
    while (std::getline(ff, line)) {
        if (!line.empty()) fens.push_back(line);
    }
    size_t N = fens.size();
    std::vector<int32_t> s16(N * 56), s19(N * 16), d9(N * 6);
    std::vector<int16_t> cf(N * 230, 0);
    std::vector<int16_t> w3(N * 128, 0);
    f16.read(reinterpret_cast<char*>(s16.data()), s16.size() * sizeof(int32_t));
    f19.read(reinterpret_cast<char*>(s19.data()), s19.size() * sizeof(int32_t));
    fd9.read(reinterpret_cast<char*>(d9.data()), d9.size() * sizeof(int32_t));
    if (fcf) fcf.read(reinterpret_cast<char*>(cf.data()), cf.size() * sizeof(int16_t));
    if (fw3) fw3.read(reinterpret_cast<char*>(w3.data()), w3.size() * sizeof(int16_t));

    std::getline(mf, line); // header
    std::vector<Sample> data;
    data.reserve(N);
    std::vector<int> train_ids, val_d9_ids;

    for (size_t i = 0; i < N; ++i) {
        std::getline(mf, line);
        const int32_t* r16 = &s16[i * 56];
        const int32_t* r19 = &s19[i * 16];
        const int32_t* rd9 = &d9[i * 6];
        if (r16[54] != 0 || r16[49] != 0 || r19[4] < 0 || r19[8] != 1) continue;

        // Parse meta: idx game_hash is_val result_w ply super_quiet u queens
        std::istringstream iss(line);
        int idx_m, is_val_m, ply_m, sq_m, u_m, q_m;
        uint64_t ghash_m;
        double res_w_m;
        iss >> idx_m >> ghash_m >> is_val_m >> res_w_m >> ply_m >> sq_m >> u_m >> q_m;

        Sample s{};
        if (!parse_fen(fens[i], s.board)) continue;
        float sign = (r16[47] == 0) ? 1.0f : -1.0f;
        s.v16_nt_w = sign * float(r16[52]);
        float r50f = float(200 - r16[48]) / 214.0f;
        float ph = float(r16[37]) / 128.0f;
        float sf = float(r16[36]) / 64.0f;
        s.w_mg = ph * r50f;
        s.w_eg = (1.0f - ph) * sf * r50f;

        double v19_sym_w = sign * 0.5 * (double(r19[3]) - double(r19[12]));
        s.v19_tmp = float(0.5 * (double(r19[3]) + double(r19[12])));
        s.y_quiet = float(1.0 / (1.0 + std::exp(-std::clamp(K_SF19 * v19_sym_w, -20.0, 20.0))));
        double exp_tmp = std::clamp(3.3 * (double(u_m) - 2.0), 4.0, 66.0);
        double v19_act_w = sign * (double(r19[3]) - exp_tmp);
        s.y_actual = float(1.0 / (1.0 + std::exp(-std::clamp(K_SF19 * v19_act_w, -20.0, 20.0))));
        s.has_d9 = (rd9[0] != 0) ? 1 : 0;
        if (s.has_d9) {
            s.y_d9 = float((rd9[2] + 0.5 * rd9[3]) / 1000.0);
            s.cp19_d9 = float(std::clamp<int32_t>(rd9[1], -1500, 1500));
            s.cp16_d9 = float(std::clamp<int32_t>(rd9[5], -1500, 1500));
        }
        s.y_game = float(res_w_m);
        for (int t = 0; t < 32; ++t) s.terms[t] = (int16_t)std::clamp<int32_t>(r16[t], -30000, 30000);
        std::memcpy(s.cfeats, &cf[i * 230], 230 * sizeof(int16_t));
        std::memcpy(s.w3c, &w3[i * 128], 128 * sizeof(int16_t));
        s.q_side[0] = (s.board.bb[0][4] != 0) ? 1 : 0;
        s.q_side[1] = (s.board.bb[1][4] != 0) ? 1 : 0;
        s.n_pcs = (uint8_t)std::clamp<int32_t>(r16[46], 2, 32);
        s.is_val = (uint8_t)is_val_m;
        s.u = (uint8_t)u_m;
        s.queens = (uint8_t)q_m;

        int id = (int)data.size();
        data.push_back(s);
        if (s.is_val) {
            if (s.has_d9) val_d9_ids.push_back(id);
        } else {
            if (mode == "d9") {
                if (s.has_d9) train_ids.push_back(id);
            } else {
                train_ids.push_back(id);
            }
        }
    }

    Layout L;
    L.init(mask);
    int D = L.total_scores;
    std::vector<float> w_mg(D, 0.0f), w_eg(D, 0.0f);

    if (D == 0) {
        Metrics b = evaluate_val(data, val_d9_ids, L, w_mg, w_eg, false);
        std::printf("BASELINE (mask=0, scores=0): val_KL=%.6f close_KL=%.6f game_KL=%.6f r_d9=%.4f r_d9_close=%.4f r_game_c=%.4f std_r=%.3f\n",
                    b.kl_all, b.kl_close, b.kl_game, b.r_d9_all, b.r_d9_close, b.r_game_close, b.std_ratio_close);
        return 0;
    }

    // Parallel full-batch / mini-batch AdamW over 4 threads
    int n_threads = 4;
    std::vector<double> m_mg(D, 0.0), v_mg(D, 0.0), m_eg(D, 0.0), v_eg(D, 0.0);
    std::vector<double> g_mg_tot(D), g_eg_tot(D);
    std::vector<double> l2_mult(D, 1.0);
    if (mode == "pquiet_hl2") {
        // Hierarchical Empirical-Bayes prior variance: coarse parents 0.35x, mid 0.85x, fine children 1.8x!
        for (int fam = 0; fam < 48; ++fam) {
            if (L.off[fam] < 0) continue;
            double m = 1.0;
            if (fam == 0 || fam == 1 || fam == 3 || fam == 5 || fam == 6 || fam == 7 || fam == 8 || fam == 9 || fam == 11 || fam == 12 || fam == 24 || fam == 26 || fam == 36 || fam == 39 || fam == 40) m = 0.35;
            else if (fam == 22 || fam == 23 || fam == 30 || fam == 32 || fam == 41 || fam == 42 || fam == 43 || fam == 44) m = 0.85;
            else if (fam == 20 || fam == 33 || fam == 34 || fam == 35) m = 1.80;
            for (int k = 0; k < L.sz[fam]; ++k) l2_mult[L.off[fam] + k] = m;
        }
    }

    // Use 16 mini-batches per epoch for fast convergence!
    const int n_batches = 16;
    double lr0 = 6.0; // in SF16 internal units, cosine decayed
    int step = 0;
    int total_steps = epochs * n_batches;

    // Deterministic shuffle of train_ids
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    auto next_u64 = [&]() {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return rng * 2685821657736338717ULL;
    };
    for (size_t i = train_ids.size() - 1; i > 0; --i) {
        std::swap(train_ids[i], train_ids[next_u64() % (i + 1)]);
    }

    for (int ep = 0; ep < epochs; ++ep) {
        size_t bsz = (train_ids.size() + n_batches - 1) / n_batches;
        for (int bi = 0; bi < n_batches; ++bi) {
            size_t lo = bi * bsz;
            size_t hi = std::min(train_ids.size(), lo + bsz);
            if (lo >= hi) continue;

            std::vector<std::vector<double>> tg_mg(n_threads, std::vector<double>(D, 0.0));
            std::vector<std::vector<double>> tg_eg(n_threads, std::vector<double>(D, 0.0));
            std::vector<double> tw_sum(n_threads, 0.0);

            auto worker = [&](int tid) {
                std::vector<FeatEntry> fv;
                fv.reserve(256);
                auto& gm = tg_mg[tid];
                auto& ge = tg_eg[tid];
                double ws = 0.0;
                for (size_t idx = lo + tid; idx < hi; idx += n_threads) {
                    const Sample& s = data[train_ids[idx]];
                    extract_features(s, L, fv);
                    double d_mg = 0.0, d_eg = 0.0;
                    for (const auto& e : fv) {
                        d_mg += w_mg[e.idx] * e.val;
                        d_eg += w_eg[e.idx] * e.val;
                    }
                    double v = s.v16_nt_w + s.w_mg * d_mg + s.w_eg * d_eg;
                    double ph_loc = std::clamp(double(s.u) / 24.0, 0.0, 1.0);
                    double k_use = (mode == "pquiet" || mode == "pquiet_hl2" || mode == "pquiet_d9") ? (0.00440 - 0.00260 * ph_loc) : K_SF16;
                    double p = 1.0 / (1.0 + std::exp(-std::clamp(k_use * v, -20.0, 20.0)));

                    double target = 0.0, wt = 0.0;
                    if (mode == "pquiet" || mode == "pquiet_hl2") {
                        double qwt = (std::abs(s.v19_tmp) <= 150.0f) ? 1.0 : 0.25;
                        // Recover v19_sym from s.y_quiet (exact inverse sigmoid) and re-apply phase-calibrated k19(ph)!
                        double yq = std::clamp(double(s.y_quiet), 1e-6, 1.0 - 1e-6);
                        double v19_sym = std::log(yq / (1.0 - yq)) / K_SF19;
                        double k19_loc = 0.00330 - 0.00130 * ph_loc;
                        target = 1.0 / (1.0 + std::exp(-std::clamp(k19_loc * v19_sym, -20.0, 20.0)));
                        wt = qwt;
                    } else if (mode == "pquiet_d9") {
                        double qwt = (std::abs(s.v19_tmp) <= 150.0f) ? 1.0 : 0.25;
                        double yq = std::clamp(double(s.y_quiet), 1e-6, 1.0 - 1e-6);
                        double v19_sym = std::log(yq / (1.0 - yq)) / K_SF19;
                        double k19_loc = 0.00330 - 0.00130 * ph_loc;
                        double ypq = 1.0 / (1.0 + std::exp(-std::clamp(k19_loc * v19_sym, -20.0, 20.0)));
                        double num = qwt * ypq;
                        double den = qwt;
                        if (s.has_d9) { num += 1.5 * s.y_d9; den += 1.5; }
                        target = num / den;
                        wt = den;
                    } else if (mode == "d9") {
                        target = s.y_d9;
                        wt = 1.0;
                    } else if (mode == "quiet") {
                        double qwt = (std::abs(s.v19_tmp) <= 150.0f) ? 1.0 : 0.25;
                        target = s.y_quiet;
                        wt = qwt;
                    } else if (mode == "sq") { // strictly quiet: drop phantom turn-flip captures (tmp>90)
                        if (s.v19_tmp < -15.0f || s.v19_tmp > 90.0f) continue;
                        target = s.y_quiet;
                        wt = 1.0;
                    } else if (mode == "actual") { // actual STM SF19 minus u-calibrated tempo (ZERO turn-flip phantom!)
                        target = s.y_actual;
                        wt = 1.0;
                    } else if (mode == "actual_d9") { // actual STM (1.0) + SF19 depth-9 search (2.0) + game (0.15)
                        double num = s.y_actual + 0.15 * s.y_game;
                        double den = 1.15;
                        if (s.has_d9) { num += 2.0 * s.y_d9; den += 2.0; }
                        target = num / den;
                        wt = den;
                    } else if (mode == "sq_d9") { // strictly quiet (1.0) + SF19 d9 (2.0) + game (0.15)
                        double qwt = (s.v19_tmp >= -15.0f && s.v19_tmp <= 90.0f) ? 1.0 : 0.0;
                        double num = qwt * s.y_quiet + (qwt > 0 ? 0.15 * s.y_game : 0.0);
                        double den = qwt + (qwt > 0 ? 0.15 : 0.0);
                        if (s.has_d9) { num += 2.0 * s.y_d9; den += 2.0; }
                        if (den <= 0.0) continue;
                        target = num / den;
                        wt = den;
                    } else if (mode == "q_d9") { // gentle quiet-first blend: quiet (1.0) + d9 (1.0) + game (0.15)
                        double qwt = (std::abs(s.v19_tmp) <= 150.0f) ? 1.0 : 0.25;
                        double num = qwt * s.y_quiet + 0.15 * s.y_game;
                        double den = qwt + 0.15;
                        if (s.has_d9) {
                            num += 1.0 * s.y_d9;
                            den += 1.0;
                        }
                        target = num / den;
                        wt = den;
                    } else { // hybrid: quiet SF19 (1.0) + d9 SF19 (3.0) + game outcome anchor (0.20)
                        double qwt = (std::abs(s.v19_tmp) <= 150.0f) ? 1.0 : 0.25;
                        double num = qwt * s.y_quiet + 0.20 * s.y_game;
                        double den = qwt + 0.20;
                        if (s.has_d9) {
                            num += 3.0 * s.y_d9;
                            den += 3.0;
                        }
                        target = num / den;
                        wt = den;
                    }
                    if (std::abs(s.v16_nt_w) <= 350.0f) wt *= 1.5;

                    double g = wt * (p - target) * k_use;
                    double gmg = g * s.w_mg;
                    double geg = g * s.w_eg;
                    for (const auto& e : fv) {
                        gm[e.idx] += gmg * e.val;
                        ge[e.idx] += geg * e.val;
                    }
                    ws += wt;
                }
                tw_sum[tid] = ws;
            };

            std::vector<std::thread> ts;
            for (int t = 0; t < n_threads; ++t) ts.emplace_back(worker, t);
            for (auto& t : ts) t.join();

            double wtot = 0.0;
            for (int t = 0; t < n_threads; ++t) wtot += tw_sum[t];
            double inv_w = 1.0 / std::max(wtot, 1.0);

            step++;
            double cos_mult = 0.5 * (1.0 + std::cos(3.141592653589793 * double(step) / double(total_steps)));
            double lr = lr0 * (0.05 + 0.95 * cos_mult);
            double b1 = 0.9, b2 = 0.999, eps = 1e-9;
            double bc1 = 1.0 - std::pow(b1, step);
            double bc2 = 1.0 - std::pow(b2, step);

            for (int d = 0; d < D; ++d) {
                double gm = 0.0, ge = 0.0;
                for (int t = 0; t < n_threads; ++t) { gm += tg_mg[t][d]; ge += tg_eg[t][d]; }
                gm = gm * inv_w + l2 * l2_mult[d] * 1e-9 * w_mg[d];
                ge = ge * inv_w + l2 * l2_mult[d] * 1e-9 * w_eg[d];

                m_mg[d] = b1 * m_mg[d] + (1.0 - b1) * gm;
                v_mg[d] = b2 * v_mg[d] + (1.0 - b2) * gm * gm;
                w_mg[d] -= float(lr * (m_mg[d] / bc1) / (std::sqrt(v_mg[d] / bc2) + eps));

                m_eg[d] = b1 * m_eg[d] + (1.0 - b1) * ge;
                v_eg[d] = b2 * v_eg[d] + (1.0 - b2) * ge * ge;
                w_eg[d] -= float(lr * (m_eg[d] / bc1) / (std::sqrt(v_eg[d] / bc2) + eps));
            }
        }
    }

    // Optional: zero out nuisance families (e.g. MAT_IMB / TERMCAL used only to absorb scale drift during fit!)
    if (drop_mask != 0) {
        for (int fam = 0; fam < 22; ++fam) {
            if ((drop_mask & (1u << fam)) && L.off[fam] >= 0) {
                for (int k = 0; k < L.sz[fam]; ++k) {
                    w_mg[L.off[fam] + k] = 0.0f;
                    w_eg[L.off[fam] + k] = 0.0f;
                }
            }
        }
    }
    // Optional: zero-mean each piece-type slice in PSQT / KPSQ tables so raw piece material values cannot drift
    if (zero_mean) {
        auto zm = [&](int base, int len) {
            double sm = 0, se = 0;
            for (int k = 0; k < len; ++k) { sm += w_mg[base + k]; se += w_eg[base + k]; }
            sm /= len; se /= len;
            for (int k = 0; k < len; ++k) { w_mg[base + k] -= float(sm); w_eg[base + k] -= float(se); }
        };
        if (L.off[21] >= 0) {
            for (int pb = 0; pb < 4; ++pb) {
                zm(L.off[21] + pb * 208, 48);
                for (int pt = 0; pt < 5; ++pt) zm(L.off[21] + pb * 208 + 48 + pt * 32, 32);
            }
        }
        for (int fam : {0, 8, 9}) {
            if (L.off[fam] >= 0) {
                zm(L.off[fam], 48); // P
                for (int pt = 0; pt < 5; ++pt) zm(L.off[fam] + 48 + pt * 32, 32); // N,B,R,Q,K
            }
        }
        if (L.off[24] >= 0) {
            for (int pb = 0; pb < 2; ++pb) {
                zm(L.off[24] + pb * 208, 48);
                for (int pt = 0; pt < 5; ++pt) zm(L.off[24] + pb * 208 + 48 + pt * 32, 32);
            }
        }
        if (L.off[36] >= 0) {
            for (int pb = 0; pb < 4; ++pb) {
                zm(L.off[36] + pb * 208, 48);
                for (int pt = 0; pt < 5; ++pt) zm(L.off[36] + pb * 208 + 48 + pt * 32, 32);
            }
        }
        for (int fam : {39, 40}) {
            if (L.off[fam] >= 0) {
                for (int pb = 0; pb < 4; ++pb) {
                    zm(L.off[fam] + pb * 208, 48);
                    for (int pt = 0; pt < 5; ++pt) zm(L.off[fam] + pb * 208 + 48 + pt * 32, 32);
                }
            }
        }
        if (L.off[18] >= 0) {
            for (int k = 0; k < 8; ++k) zm(L.off[18] + k * 8, 8);
        }
        for (int fam : {15, 26}) {
            if (L.off[fam] >= 0) {
                const int moff[4] = {0, 9, 23, 38};
                const int mlen[4] = {9, 14, 15, 28};
                for (int q = 0; q < 2; ++q)
                    for (int pt = 0; pt < 4; ++pt)
                        zm(L.off[fam] + q * 66 + moff[pt], mlen[pt]);
            }
        }
        const int zcnts[4] = {1, 3, 4, 6};
        if (zero_mean == 1)
        for (int fi = 0; fi < 4; ++fi) {
            int fam = fi + 1;
            if (L.off[fam] >= 0) {
                for (int z = 0; z < zcnts[fi]; ++z) {
                    for (int opp = 0; opp < 2; ++opp) {
                        int b = L.off[fam] + z * 608 + opp * 304;
                        zm(b, 48);
                        for (int pt = 0; pt < 4; ++pt) zm(b + 48 + pt * 64, 64);
                    }
                }
            }
        }
    }

    double rms_w = 0.0, max_w = 0.0;
    for (int d = 0; d < D; ++d) {
        rms_w += w_mg[d] * w_mg[d] + w_eg[d] * w_eg[d];
        max_w = std::max(max_w, std::max(std::fabs((double)w_mg[d]), std::fabs((double)w_eg[d])));
    }
    rms_w = std::sqrt(rms_w / (2.0 * D));

    Metrics m_q = evaluate_val(data, val_d9_ids, L, w_mg, w_eg, true, 1.0);
    Metrics m_h = evaluate_val(data, val_d9_ids, L, w_mg, w_eg, true, 0.75);
    std::printf(
        "mask=0x%010llx mode=%-6s l2=%-5g D=%4d rms=%5.1f max=%5.0f | Q1.0: val_KL=%.6f close_KL=%.6f game_KL=%.6f r_d9=%.4f r_d9_c=%.4f r_gm_c=%.4f std_r=%.3f | Q0.75: val_KL=%.6f close_KL=%.6f\n",
        (unsigned long long)mask, mode.c_str(), l2, D, rms_w, max_w,
        m_q.kl_all, m_q.kl_close, m_q.kl_game, m_q.r_d9_all, m_q.r_d9_close, m_q.r_game_close, m_q.std_ratio_close,
        m_h.kl_all, m_h.kl_close
    );

    if (!out_path.empty()) {
        std::ofstream ofs(out_path, std::ios::binary);
        uint32_t hdr[4] = {0x52335754u, (uint32_t)D, (uint32_t)(mask & 0xFFFFFFFFULL), (uint32_t)(mask >> 32)};
        ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(w_mg.data()), D * sizeof(float));
        ofs.write(reinterpret_cast<const char*>(w_eg.data()), D * sizeof(float));
        std::cerr << "Saved weights -> " << out_path << " (D=" << D << " Scores)\n";
    }
    return 0;
}
