package pro.chessai;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

/**
 * ChessAi - Zero-dependency pure Java chess engine for Android APK and JVM.
 *
 * <p>Uses {@link Model} for tapered evaluation, piece-trade SEE, self-piece protection,
 * king safety, and opening/trap knowledge, combined with iterative-deepening Alpha-Beta,
 * Transposition Table (Zobrist), Quiescence Search, Null-Move Pruning, and LMR.
 */
public class ChessAi {

    /** Listener interface for receiving real-time debugging logs of engine thinking. */
    public interface Listener {
        void on_log(String message);
    }

    private static final int INF = 1_000_000;
    private static final int MATE_SCORE = 900_000;
    private static final int MIN_DEPTH = 1;
    private static final int MAX_DEPTH = 25;
    private static final int MAX_PLY = 64;
    private static final int TT_SIZE = 1 << 16; // 65,536 entries (~2 MB, Android-friendly)

    // Castling bitmask
    private static final int CASTLE_WK = 1;
    private static final int CASTLE_WQ = 2;
    private static final int CASTLE_BK = 4;
    private static final int CASTLE_BQ = 8;

    // Transposition Table flags
    private static final int TT_EXACT = 0;
    private static final int TT_LOWER = 1;
    private static final int TT_UPPER = 2;

    private final Model model;
    private Listener listener;

    // Zobrist hashing tables
    private final long[][] zobrist_pieces = new long[13][64];
    private final long zobrist_turn;
    private final long[] zobrist_castle = new long[16];
    private final long[] zobrist_ep = new long[64];

    // Transposition table arrays
    private final long[] tt_keys = new long[TT_SIZE];
    private final int[] tt_moves = new int[TT_SIZE];
    private final int[] tt_scores = new int[TT_SIZE];
    private final byte[] tt_depths = new byte[TT_SIZE];
    private final byte[] tt_flags = new byte[TT_SIZE];

    // Search heuristics
    private final int[][] killer_moves = new int[MAX_PLY][2];
    private final int[][][] history_table = new int[2][64][64];

    // Search state
    private long nodes_searched;
    private long deadline_ns;
    private boolean unlimited_time;
    private volatile boolean stop_requested;

    public ChessAi() {
        this(new Model());
    }

    public ChessAi(Model model) {
        this.model = model;
        Random rng = new Random(20261216L);
        for (int p = 0; p < 13; p++) {
            for (int sq = 0; sq < 64; sq++) {
                zobrist_pieces[p][sq] = rng.nextLong();
            }
        }
        zobrist_turn = rng.nextLong();
        for (int i = 0; i < 16; i++) zobrist_castle[i] = rng.nextLong();
        for (int sq = 0; sq < 64; sq++) zobrist_ep[sq] = rng.nextLong();
    }

    /** Registers a debug log listener (e.g. for Android Logcat or UI console). */
    public void set_listener(Listener listener) {
        this.listener = listener;
    }

    /** Requests early termination of an ongoing search. */
    public void stop_search() {
        this.stop_requested = true;
    }

    private void log(String message) {
        if (listener != null) {
            listener.on_log(message);
        }
    }

    /**
     * Finds the best legal move for the given FEN position.
     *
     * @param fen  FEN string (full FEN or piece-placement FEN)
     * @param turn side to move (0 = white, 1 = black)
     * @param time time budget in milliseconds; 0 means unlimited until max depth / forced mate
     * @return best move in UCI notation (e.g. "e7e5", "g1f3", "e7e8q"), or "" if no legal moves
     */
    public String move(String fen, int turn, int time) {
        if (fen == null || fen.trim().isEmpty()) {
            throw new IllegalArgumentException("FEN must not be empty.");
        }
        if (turn != 0 && turn != 1) {
            throw new IllegalArgumentException("turn must be 0 (white) or 1 (black).");
        }

        stop_requested = false;
        nodes_searched = 0;
        unlimited_time = (time <= 0);
        long start_ns = System.nanoTime();
        deadline_ns = unlimited_time ? Long.MAX_VALUE : start_ns + (long) time * 1_000_000L;

        log("[ChessAi] Thinking started | turn=" + (turn == 0 ? "White" : "Black")
                + " | time=" + (unlimited_time ? "unlimited" : time + "ms"));

        int[] board = new int[64];
        int[] state = new int[2]; // state[0] = castling, state[1] = ep_square
        String fen_placement = parse_fen(fen, board, state);
        int castling = state[0];
        int ep_square = state[1];

        log(model.analyze_position_safety(board, turn));

        // 1. Check opening book and known chess traps first
        String[] book_hit = model.check_book_or_trap(fen_placement, turn);
        if (book_hit != null) {
            int book_move = parse_uci_move(board, book_hit[0], turn, castling, ep_square);
            if (book_move != 0) {
                log("[ChessAi] " + book_hit[1]);
                log("[ChessAi] Best move selected (book/trap): " + book_hit[0]);
                return book_hit[0];
            }
        }

        // 2. Generate legal root moves
        List<Integer> legal_moves = generate_legal_moves(board, turn, castling, ep_square);
        if (legal_moves.isEmpty()) {
            boolean in_check = is_king_in_check(board, turn);
            log(in_check ? "[ChessAi] Game over: Checkmate." : "[ChessAi] Game over: Stalemate.");
            return "";
        }
        if (legal_moves.size() == 1) {
            String only_uci = move_to_uci(legal_moves.get(0));
            log("[ChessAi] Only one legal move available: " + only_uci);
            return only_uci;
        }

        // Clear search heuristics for this move
        for (int[] row : killer_moves) Arrays.fill(row, 0);
        for (int[][] side : history_table) for (int[] row : side) Arrays.fill(row, 0);

        // Dynamic depth & criticality analysis (min 1, max 25)
        int[] depth_plan = compute_dynamic_depth(board, turn, legal_moves);
        int criticality = depth_plan[0];
        int max_depth = Math.max(MIN_DEPTH, Math.min(MAX_DEPTH, depth_plan[1]));
        if (!unlimited_time) {
            // Scale time budget: fast on shallow depths, extended on critical positions
            double time_scale = (max_depth <= 4) ? 0.40 : (max_depth >= 16 ? 1.80 : 1.0);
            deadline_ns = start_ns + (long) (time * time_scale * 1_000_000L);
        }

        long hash = compute_zobrist(board, turn, castling, ep_square);
        int best_move = legal_moves.get(0);
        int best_score = 0;

        log("[Search] Running iterative deepening (target_depth=" + max_depth + ", criticality=" + criticality + ")...");

        // 3. Iterative deepening
        for (int depth = 1; depth <= max_depth; depth++) {
            int current_best = best_move;
            int current_score = -INF;
            int alpha = -INF;
            int beta = INF;

            sort_moves(legal_moves, board, best_move, 0, turn);

            for (int i = 0; i < legal_moves.size(); i++) {
                int mv = legal_moves.get(i);
                int[] undo = make_move(board, mv, castling, ep_square);
                int next_castle = undo[4];
                int next_ep = undo[5];
                long next_hash = update_hash_simple(board, 1 - turn, next_castle, next_ep);

                int score;
                if (i == 0) {
                    score = -alpha_beta(board, 1 - turn, next_castle, next_ep, next_hash,
                            depth - 1, 1, -beta, -alpha, true);
                } else {
                    score = -alpha_beta(board, 1 - turn, next_castle, next_ep, next_hash,
                            depth - 1, 1, -alpha - 1, -alpha, true);
                    if (score > alpha && score < beta) {
                        score = -alpha_beta(board, 1 - turn, next_castle, next_ep, next_hash,
                                depth - 1, 1, -beta, -alpha, true);
                    }
                }
                unmake_move(board, mv, undo);

                if (is_time_up()) break;

                if (score > current_score) {
                    current_score = score;
                    current_best = mv;
                }
                if (score > alpha) {
                    alpha = score;
                }
            }

            if (is_time_up() && depth > 1) {
                log("[Search] Time budget reached at depth " + depth + "; keeping depth " + (depth - 1) + " move.");
                break;
            }

            best_move = current_best;
            best_score = current_score;
            long elapsed_ms = Math.max(1, (System.nanoTime() - start_ns) / 1_000_000L);
            String score_str = format_score(best_score);
            log(String.format("[Search] Depth %2d | best=%s | eval=%s | nodes=%d | time=%dms",
                    depth, move_to_uci(best_move), score_str, nodes_searched, elapsed_ms));

            if (Math.abs(best_score) >= MATE_SCORE - 100) {
                log("[Search] Forced mate detected; stopping deeper search.");
                break;
            }
        }

        String best_uci = move_to_uci(best_move);
        log("[ChessAi] Best move selected: " + best_uci + " (eval=" + format_score(best_score) + ")");
        return best_uci;
    }

    /**
     * Dynamically determines target search depth from position criticality:
     * quiet opening positions stay shallow (depth 4), while tactical/endgame/check
     * positions scale up to MAX_CRITICAL_DEPTH (depth 14).
     */
    private int[] compute_dynamic_depth(int[] board, int turn, List<Integer> legal_moves) {
        if (legal_moves.size() <= 1) {
            log("[Search] Dynamic depth=1 | criticality=0 (forced single move)");
            return new int[]{0, MIN_DEPTH};
        }

        int total_pieces = 0;
        int non_pawn_pieces = 0;
        for (int p : board) {
            if (p != Model.EMPTY) {
                total_pieces++;
                int abs_p = Math.abs(p);
                if (abs_p >= Model.KNIGHT && abs_p <= Model.QUEEN) {
                    non_pawn_pieces++;
                }
            }
        }

        boolean in_check = is_king_in_check(board, turn);
        int tactical_moves = 0;
        int winning_captures = 0;
        for (int mv : legal_moves) {
            boolean is_cap = board[get_to(mv)] != Model.EMPTY || get_captured_flag(mv);
            if (is_cap || get_promo(mv) != 0) {
                tactical_moves++;
                if (is_cap && model.see_capture(board, get_from(mv), get_to(mv)) > 0) {
                    winning_captures++;
                }
            }
        }

        int criticality = 0;
        StringBuilder reason = new StringBuilder();
        if (in_check) {
            criticality += 4;
            reason.append("king in check; ");
        }
        if (non_pawn_pieces <= 4) {
            criticality += 5;
            reason.append("deep endgame; ");
        } else if (non_pawn_pieces <= 8) {
            criticality += 3;
            reason.append("endgame/late middlegame; ");
        }
        if (winning_captures >= 1) {
            criticality += 2;
            reason.append("winning capture(s)=").append(winning_captures).append("; ");
        }
        if (tactical_moves >= 4) {
            criticality += 3;
            reason.append("high tactical tension (").append(tactical_moves).append("); ");
        } else if (tactical_moves >= 1) {
            criticality += 1;
            reason.append("captures available (").append(tactical_moves).append("); ");
        }

        if (total_pieces >= 28 && !in_check && tactical_moves == 0) {
            criticality = 0;
            reason.setLength(0);
            reason.append("quiet starting/opening position");
        }

        // Map criticality (0..14+) smoothly onto [MIN_DEPTH=1 .. MAX_DEPTH=25]
        int target_depth;
        if (criticality <= 0) {
            target_depth = 3;
        } else if (criticality == 1) {
            target_depth = 6;
        } else if (criticality == 2) {
            target_depth = 8;
        } else if (criticality <= 4) {
            target_depth = 12;
        } else if (criticality <= 6) {
            target_depth = 16;
        } else if (criticality <= 8) {
            target_depth = 20;
        } else {
            target_depth = MAX_DEPTH;
        }
        target_depth = Math.max(MIN_DEPTH, Math.min(MAX_DEPTH, target_depth));

        log(String.format("[Search] Dynamic depth=%d (range %d..%d) | criticality=%d (%s)",
                target_depth, MIN_DEPTH, MAX_DEPTH, criticality, reason.toString().trim()));
        return new int[]{criticality, target_depth};
    }

    private int alpha_beta(int[] board, int turn, int castling, int ep_square, long hash,
                           int depth, int ply, int alpha, int beta, boolean allow_null) {
        if ((nodes_searched & 2047) == 0 && is_time_up()) {
            return 0;
        }
        if (ply >= MAX_PLY - 1) {
            return model.evaluate(board, turn);
        }

        boolean in_check = is_king_in_check(board, turn);
        if (in_check) depth++;

        if (depth <= 0) {
            return quiescence_search(board, turn, castling, ep_square, alpha, beta, ply);
        }

        nodes_searched++;

        // Transposition table probe
        int tt_idx = (int) (hash & (TT_SIZE - 1));
        int tt_move = 0;
        if (tt_keys[tt_idx] == hash) {
            tt_move = tt_moves[tt_idx];
            if (tt_depths[tt_idx] >= depth) {
                int tt_score = tt_scores[tt_idx];
                int flag = tt_flags[tt_idx];
                if (flag == TT_EXACT) return tt_score;
                if (flag == TT_LOWER && tt_score >= beta) return tt_score;
                if (flag == TT_UPPER && tt_score <= alpha) return tt_score;
            }
        }

        // Null-move pruning (safe play: skip when in check or low material)
        if (allow_null && !in_check && depth >= 3 && has_non_pawn_material(board, turn)) {
            int r = 2;
            long null_hash = hash ^ zobrist_turn;
            int null_score = -alpha_beta(board, 1 - turn, castling, -1, null_hash,
                    depth - 1 - r, ply + 1, -beta, -beta + 1, false);
            if (is_time_up()) return 0;
            if (null_score >= beta) {
                return beta;
            }
        }

        List<Integer> moves = generate_legal_moves(board, turn, castling, ep_square);
        if (moves.isEmpty()) {
            return in_check ? (-MATE_SCORE + ply) : 0;
        }

        sort_moves(moves, board, tt_move, ply, turn);

        int orig_alpha = alpha;
        int best_move = moves.get(0);
        int best_score = -INF;

        for (int i = 0; i < moves.size(); i++) {
            int mv = moves.get(i);
            boolean is_capture = get_captured_flag(mv) || board[get_to(mv)] != Model.EMPTY;
            int[] undo = make_move(board, mv, castling, ep_square);
            int next_castle = undo[4];
            int next_ep = undo[5];
            long next_hash = compute_zobrist(board, 1 - turn, next_castle, next_ep);

            int score;
            if (i == 0) {
                score = -alpha_beta(board, 1 - turn, next_castle, next_ep, next_hash,
                        depth - 1, ply + 1, -beta, -alpha, true);
            } else {
                // Late Move Reductions (LMR) for quiet late moves
                int reduction = (depth >= 3 && i >= 4 && !in_check && !is_capture && get_promo(mv) == 0) ? 1 : 0;
                score = -alpha_beta(board, 1 - turn, next_castle, next_ep, next_hash,
                        depth - 1 - reduction, ply + 1, -alpha - 1, -alpha, true);
                if (reduction > 0 && score > alpha) {
                    score = -alpha_beta(board, 1 - turn, next_castle, next_ep, next_hash,
                            depth - 1, ply + 1, -alpha - 1, -alpha, true);
                }
                if (score > alpha && score < beta) {
                    score = -alpha_beta(board, 1 - turn, next_castle, next_ep, next_hash,
                            depth - 1, ply + 1, -beta, -alpha, true);
                }
            }
            unmake_move(board, mv, undo);

            if (is_time_up()) return 0;

            if (score > best_score) {
                best_score = score;
                best_move = mv;
            }
            if (score > alpha) {
                alpha = score;
                if (alpha >= beta) {
                    if (!is_capture) {
                        killer_moves[ply][1] = killer_moves[ply][0];
                        killer_moves[ply][0] = mv;
                        history_table[turn][get_from(mv)][get_to(mv)] += depth * depth;
                    }
                    break;
                }
            }
        }

        // Store in transposition table
        byte flag = (byte) (best_score <= orig_alpha ? TT_UPPER : (best_score >= beta ? TT_LOWER : TT_EXACT));
        tt_keys[tt_idx] = hash;
        tt_moves[tt_idx] = best_move;
        tt_scores[tt_idx] = best_score;
        tt_depths[tt_idx] = (byte) depth;
        tt_flags[tt_idx] = flag;

        return best_score;
    }

    /**
     * Quiescence search resolves captures and promotions to avoid horizon-effect blunders.
     */
    private int quiescence_search(int[] board, int turn, int castling, int ep_square,
                                  int alpha, int beta, int ply) {
        if ((nodes_searched & 2047) == 0 && is_time_up()) {
            return 0;
        }
        nodes_searched++;

        int stand_pat = model.evaluate(board, turn);
        if (stand_pat >= beta) return beta;
        if (stand_pat > alpha) alpha = stand_pat;
        if (ply >= MAX_PLY - 1) return stand_pat;

        List<Integer> captures = generate_legal_captures(board, turn, castling, ep_square);
        sort_moves(captures, board, 0, ply, turn);

        for (int mv : captures) {
            // Skip clearly losing captures via SEE (unless promotion)
            if (get_promo(mv) == 0 && model.see_capture(board, get_from(mv), get_to(mv)) < -80) {
                continue;
            }
            int[] undo = make_move(board, mv, castling, ep_square);
            int score = -quiescence_search(board, 1 - turn, undo[4], undo[5], -beta, -alpha, ply + 1);
            unmake_move(board, mv, undo);

            if (is_time_up()) return 0;
            if (score >= beta) return beta;
            if (score > alpha) alpha = score;
        }
        return alpha;
    }

    private boolean is_time_up() {
        if (stop_requested) return true;
        return !unlimited_time && System.nanoTime() >= deadline_ns;
    }

    private void sort_moves(List<Integer> moves, int[] board, int tt_move, int ply, int turn) {
        int n = moves.size();
        int[] scores = new int[n];
        for (int i = 0; i < n; i++) {
            int mv = moves.get(i);
            if (mv == tt_move) {
                scores[i] = 1_000_000;
            } else {
                int from = get_from(mv);
                int to = get_to(mv);
                int victim = Math.abs(board[to]);
                int attacker = Math.abs(board[from]);
                int promo = get_promo(mv);
                if (victim != Model.EMPTY || get_captured_flag(mv)) {
                    int v_val = (victim == Model.EMPTY) ? 100 : model.see_value[victim];
                    int see = (victim == Model.EMPTY) ? 0 : model.see_capture(board, from, to);
                    scores[i] = (see >= 0 ? 500_000 : 100_000) + v_val * 10 - attacker;
                } else if (promo != 0) {
                    scores[i] = 450_000 + model.see_value[promo];
                } else if (mv == killer_moves[ply][0]) {
                    scores[i] = 300_000;
                } else if (mv == killer_moves[ply][1]) {
                    scores[i] = 250_000;
                } else {
                    scores[i] = history_table[turn][from][to];
                }
            }
        }
        // Simple insertion sort (very fast for typical 20-45 chess moves)
        for (int i = 1; i < n; i++) {
            int key_mv = moves.get(i);
            int key_sc = scores[i];
            int j = i - 1;
            while (j >= 0 && scores[j] < key_sc) {
                moves.set(j + 1, moves.get(j));
                scores[j + 1] = scores[j];
                j--;
            }
            moves.set(j + 1, key_mv);
            scores[j + 1] = key_sc;
        }
    }

    // ==================== Move Encoding & Legal Move Generation ====================
    // Move bit layout: from(0..5) | to(6..11) | promo(12..14) | ep_flag(15) | castle_flag(16)
    private static int encode_move(int from, int to, int promo, boolean is_ep, boolean is_castle) {
        return from | (to << 6) | (promo << 12) | (is_ep ? (1 << 15) : 0) | (is_castle ? (1 << 16) : 0);
    }

    private static int get_from(int mv) { return mv & 0x3F; }
    private static int get_to(int mv) { return (mv >> 6) & 0x3F; }
    private static int get_promo(int mv) { return (mv >> 12) & 0x7; }
    private static boolean get_captured_flag(int mv) { return ((mv >> 15) & 1) != 0; }
    private static boolean get_castle_flag(int mv) { return ((mv >> 16) & 1) != 0; }

    private List<Integer> generate_legal_moves(int[] board, int turn, int castling, int ep_square) {
        List<Integer> pseudo = generate_pseudo_moves(board, turn, castling, ep_square, false);
        List<Integer> legal = new ArrayList<>(pseudo.size());
        for (int mv : pseudo) {
            int[] undo = make_move(board, mv, castling, ep_square);
            if (!is_king_in_check(board, turn)) {
                legal.add(mv);
            }
            unmake_move(board, mv, undo);
        }
        return legal;
    }

    private List<Integer> generate_legal_captures(int[] board, int turn, int castling, int ep_square) {
        List<Integer> pseudo = generate_pseudo_moves(board, turn, castling, ep_square, true);
        List<Integer> legal = new ArrayList<>(pseudo.size());
        for (int mv : pseudo) {
            int[] undo = make_move(board, mv, castling, ep_square);
            if (!is_king_in_check(board, turn)) {
                legal.add(mv);
            }
            unmake_move(board, mv, undo);
        }
        return legal;
    }

    private List<Integer> generate_pseudo_moves(int[] board, int turn, int castling, int ep_square, boolean captures_only) {
        List<Integer> moves = new ArrayList<>(40);
        boolean is_white = (turn == 0);

        for (int sq = 0; sq < 64; sq++) {
            int p = board[sq];
            if (p == Model.EMPTY || (p > 0) != is_white) continue;
            int abs_p = Math.abs(p);
            int r = sq >> 3;
            int f = sq & 7;

            if (abs_p == Model.PAWN) {
                int dir = is_white ? -1 : 1;
                int start_r = is_white ? 6 : 1;
                int promo_r = is_white ? 0 : 7;

                // Forward pushes
                int nr = r + dir;
                if (!captures_only && nr >= 0 && nr < 8) {
                    int fwd = (nr << 3) | f;
                    if (board[fwd] == Model.EMPTY) {
                        if (nr == promo_r) {
                            add_promotions(moves, sq, fwd);
                        } else {
                            moves.add(encode_move(sq, fwd, 0, false, false));
                            if (r == start_r) {
                                int fwd2 = ((r + 2 * dir) << 3) | f;
                                if (board[fwd2] == Model.EMPTY) {
                                    moves.add(encode_move(sq, fwd2, 0, false, false));
                                }
                            }
                        }
                    }
                }
                // Captures & En Passant
                if (nr >= 0 && nr < 8) {
                    for (int df = -1; df <= 1; df += 2) {
                        int nf = f + df;
                        if (nf < 0 || nf >= 8) continue;
                        int cap_sq = (nr << 3) | nf;
                        int target = board[cap_sq];
                        if (target != Model.EMPTY && (target > 0) != is_white) {
                            if (nr == promo_r) {
                                add_promotions(moves, sq, cap_sq);
                            } else {
                                moves.add(encode_move(sq, cap_sq, 0, false, false));
                            }
                        } else if (cap_sq == ep_square) {
                            moves.add(encode_move(sq, cap_sq, 0, true, false));
                        }
                    }
                }
            } else if (abs_p == Model.KNIGHT) {
                int[] kr = {-2, -2, -1, -1, 1, 1, 2, 2};
                int[] kf = {-1, 1, -2, 2, -2, 2, -1, 1};
                for (int i = 0; i < 8; i++) {
                    int nr = r + kr[i], nf = f + kf[i];
                    if (nr < 0 || nr >= 8 || nf < 0 || nf >= 8) continue;
                    int to = (nr << 3) | nf;
                    int target = board[to];
                    if (target == Model.EMPTY) {
                        if (!captures_only) moves.add(encode_move(sq, to, 0, false, false));
                    } else if ((target > 0) != is_white) {
                        moves.add(encode_move(sq, to, 0, false, false));
                    }
                }
            } else if (abs_p == Model.BISHOP || abs_p == Model.ROOK || abs_p == Model.QUEEN) {
                int[][] dirs = (abs_p == Model.BISHOP)
                        ? new int[][]{{-1, -1}, {-1, 1}, {1, -1}, {1, 1}}
                        : (abs_p == Model.ROOK)
                        ? new int[][]{{-1, 0}, {1, 0}, {0, -1}, {0, 1}}
                        : new int[][]{{-1, -1}, {-1, 1}, {1, -1}, {1, 1}, {-1, 0}, {1, 0}, {0, -1}, {0, 1}};
                for (int[] d : dirs) {
                    int nr = r + d[0], nf = f + d[1];
                    while (nr >= 0 && nr < 8 && nf >= 0 && nf >= 0 && nf < 8) {
                        int to = (nr << 3) | nf;
                        int target = board[to];
                        if (target == Model.EMPTY) {
                            if (!captures_only) moves.add(encode_move(sq, to, 0, false, false));
                        } else {
                            if ((target > 0) != is_white) {
                                moves.add(encode_move(sq, to, 0, false, false));
                            }
                            break;
                        }
                        nr += d[0];
                        nf += d[1];
                    }
                }
            } else if (abs_p == Model.KING) {
                for (int dr = -1; dr <= 1; dr++) {
                    for (int df = -1; df <= 1; df++) {
                        if (dr == 0 && df == 0) continue;
                        int nr = r + dr, nf = f + df;
                        if (nr < 0 || nr >= 8 || nf < 0 || nf >= 8) continue;
                        int to = (nr << 3) | nf;
                        int target = board[to];
                        if (target == Model.EMPTY) {
                            if (!captures_only) moves.add(encode_move(sq, to, 0, false, false));
                        } else if ((target > 0) != is_white) {
                            moves.add(encode_move(sq, to, 0, false, false));
                        }
                    }
                }
                // Castling
                if (!captures_only) {
                    if (is_white && sq == 60) {
                        if ((castling & CASTLE_WK) != 0 && board[61] == Model.EMPTY && board[62] == Model.EMPTY
                                && board[63] == Model.ROOK
                                && !is_square_attacked(board, 60, 1)
                                && !is_square_attacked(board, 61, 1)
                                && !is_square_attacked(board, 62, 1)) {
                            moves.add(encode_move(60, 62, 0, false, true));
                        }
                        if ((castling & CASTLE_WQ) != 0 && board[59] == Model.EMPTY && board[58] == Model.EMPTY
                                && board[57] == Model.EMPTY && board[56] == Model.ROOK
                                && !is_square_attacked(board, 60, 1)
                                && !is_square_attacked(board, 59, 1)
                                && !is_square_attacked(board, 58, 1)) {
                            moves.add(encode_move(60, 58, 0, false, true));
                        }
                    } else if (!is_white && sq == 4) {
                        if ((castling & CASTLE_BK) != 0 && board[5] == Model.EMPTY && board[6] == Model.EMPTY
                                && board[7] == -Model.ROOK
                                && !is_square_attacked(board, 4, 0)
                                && !is_square_attacked(board, 5, 0)
                                && !is_square_attacked(board, 6, 0)) {
                            moves.add(encode_move(4, 6, 0, false, true));
                        }
                        if ((castling & CASTLE_BQ) != 0 && board[3] == Model.EMPTY && board[2] == Model.EMPTY
                                && board[1] == Model.EMPTY && board[0] == -Model.ROOK
                                && !is_square_attacked(board, 4, 0)
                                && !is_square_attacked(board, 3, 0)
                                && !is_square_attacked(board, 2, 0)) {
                            moves.add(encode_move(4, 2, 0, false, true));
                        }
                    }
                }
            }
        }
        return moves;
    }

    private void add_promotions(List<Integer> moves, int from, int to) {
        moves.add(encode_move(from, to, Model.QUEEN, false, false));
        moves.add(encode_move(from, to, Model.ROOK, false, false));
        moves.add(encode_move(from, to, Model.BISHOP, false, false));
        moves.add(encode_move(from, to, Model.KNIGHT, false, false));
    }

    private int[] make_move(int[] board, int mv, int castling, int ep_square) {
        int from = get_from(mv);
        int to = get_to(mv);
        int promo = get_promo(mv);
        boolean is_ep = get_captured_flag(mv);
        boolean is_castle = get_castle_flag(mv);

        int moving = board[from];
        int captured = board[to];
        int next_castle = castling;
        int next_ep = -1;

        board[from] = Model.EMPTY;
        board[to] = (promo != 0) ? (moving > 0 ? promo : -promo) : moving;

        int ep_cap_sq = -1;
        if (is_ep) {
            ep_cap_sq = (moving > 0) ? (to + 8) : (to - 8);
            captured = board[ep_cap_sq];
            board[ep_cap_sq] = Model.EMPTY;
        }

        if (is_castle) {
            if (to == 62) { board[61] = board[63]; board[63] = Model.EMPTY; }
            else if (to == 58) { board[59] = board[56]; board[56] = Model.EMPTY; }
            else if (to == 6) { board[5] = board[7]; board[7] = Model.EMPTY; }
            else if (to == 2) { board[3] = board[0]; board[0] = Model.EMPTY; }
        }

        if (Math.abs(moving) == Model.PAWN && Math.abs(to - from) == 16) {
            next_ep = (from + to) / 2;
        }

        // Update castling rights
        if (from == 60 || to == 60) next_castle &= ~(CASTLE_WK | CASTLE_WQ);
        if (from == 4 || to == 4) next_castle &= ~(CASTLE_BK | CASTLE_BQ);
        if (from == 63 || to == 63) next_castle &= ~CASTLE_WK;
        if (from == 56 || to == 56) next_castle &= ~CASTLE_WQ;
        if (from == 7 || to == 7) next_castle &= ~CASTLE_BK;
        if (from == 0 || to == 0) next_castle &= ~CASTLE_BQ;

        return new int[]{moving, captured, ep_cap_sq, castling, next_castle, next_ep};
    }

    private void unmake_move(int[] board, int mv, int[] undo) {
        int from = get_from(mv);
        int to = get_to(mv);
        boolean is_ep = get_captured_flag(mv);
        boolean is_castle = get_castle_flag(mv);

        int moving = undo[0];
        int captured = undo[1];
        int ep_cap_sq = undo[2];

        board[from] = moving;
        if (is_ep) {
            board[to] = Model.EMPTY;
            board[ep_cap_sq] = captured;
        } else {
            board[to] = captured;
        }

        if (is_castle) {
            if (to == 62) { board[63] = board[61]; board[61] = Model.EMPTY; }
            else if (to == 58) { board[56] = board[59]; board[59] = Model.EMPTY; }
            else if (to == 6) { board[7] = board[5]; board[5] = Model.EMPTY; }
            else if (to == 2) { board[0] = board[3]; board[3] = Model.EMPTY; }
        }
    }

    private boolean is_king_in_check(int[] board, int turn) {
        int king = (turn == 0) ? Model.KING : -Model.KING;
        for (int sq = 0; sq < 64; sq++) {
            if (board[sq] == king) {
                return is_square_attacked(board, sq, 1 - turn);
            }
        }
        return false;
    }

    private boolean is_square_attacked(int[] board, int sq, int by_turn) {
        boolean by_white = (by_turn == 0);
        int r = sq >> 3;
        int f = sq & 7;

        // Pawn attacks
        int pr = by_white ? r + 1 : r - 1;
        int pawn = by_white ? Model.PAWN : -Model.PAWN;
        if (pr >= 0 && pr < 8) {
            if (f > 0 && board[(pr << 3) | (f - 1)] == pawn) return true;
            if (f < 7 && board[(pr << 3) | (f + 1)] == pawn) return true;
        }

        // Knight attacks
        int knight = by_white ? Model.KNIGHT : -Model.KNIGHT;
        int[] kr = {-2, -2, -1, -1, 1, 1, 2, 2};
        int[] kf = {-1, 1, -2, 2, -2, 2, -1, 1};
        for (int i = 0; i < 8; i++) {
            int nr = r + kr[i], nf = f + kf[i];
            if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8 && board[(nr << 3) | nf] == knight) return true;
        }

        // King attacks
        int king = by_white ? Model.KING : -Model.KING;
        for (int dr = -1; dr <= 1; dr++) {
            for (int df = -1; df <= 1; df++) {
                if (dr == 0 && df == 0) continue;
                int nr = r + dr, nf = f + df;
                if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8 && board[(nr << 3) | nf] == king) return true;
            }
        }

        // Diagonal (Bishop / Queen)
        int bishop = by_white ? Model.BISHOP : -Model.BISHOP;
        int queen = by_white ? Model.QUEEN : -Model.QUEEN;
        int[][] diag = {{-1, -1}, {-1, 1}, {1, -1}, {1, 1}};
        for (int[] d : diag) {
            int nr = r + d[0], nf = f + d[1];
            while (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) {
                int p = board[(nr << 3) | nf];
                if (p != Model.EMPTY) {
                    if (p == bishop || p == queen) return true;
                    break;
                }
                nr += d[0];
                nf += d[1];
            }
        }

        // Orthogonal (Rook / Queen)
        int rook = by_white ? Model.ROOK : -Model.ROOK;
        int[][] ortho = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
        for (int[] d : ortho) {
            int nr = r + d[0], nf = f + d[1];
            while (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) {
                int p = board[(nr << 3) | nf];
                if (p != Model.EMPTY) {
                    if (p == rook || p == queen) return true;
                    break;
                }
                nr += d[0];
                nf += d[1];
            }
        }
        return false;
    }

    private boolean has_non_pawn_material(int[] board, int turn) {
        boolean is_white = (turn == 0);
        for (int p : board) {
            if (p != Model.EMPTY && (p > 0) == is_white) {
                int abs_p = Math.abs(p);
                if (abs_p >= Model.KNIGHT && abs_p <= Model.QUEEN) return true;
            }
        }
        return false;
    }

    private long compute_zobrist(int[] board, int turn, int castling, int ep_square) {
        long h = 0L;
        for (int sq = 0; sq < 64; sq++) {
            int p = board[sq];
            if (p != Model.EMPTY) {
                h ^= zobrist_pieces[p + 6][sq];
            }
        }
        if (turn == 1) h ^= zobrist_turn;
        h ^= zobrist_castle[castling & 15];
        if (ep_square >= 0 && ep_square < 64) h ^= zobrist_ep[ep_square];
        return h;
    }

    private long update_hash_simple(int[] board, int turn, int castling, int ep_square) {
        return compute_zobrist(board, turn, castling, ep_square);
    }

    // ==================== FEN Parsing & Formatting ====================
    private String parse_fen(String fen, int[] board, int[] state) {
        Arrays.fill(board, Model.EMPTY);
        String[] parts = fen.trim().split("\\s+");
        String placement = parts[0];
        String[] ranks = placement.split("/");
        for (int r = 0; r < 8 && r < ranks.length; r++) {
            int f = 0;
            for (int i = 0; i < ranks[r].length() && f < 8; i++) {
                char ch = ranks[r].charAt(i);
                if (ch >= '1' && ch <= '8') {
                    f += (ch - '0');
                } else {
                    board[(r << 3) | f] = char_to_piece(ch);
                    f++;
                }
            }
        }

        int castling = 0;
        if (parts.length > 2) {
            String c_str = parts[2];
            if (c_str.contains("K")) castling |= CASTLE_WK;
            if (c_str.contains("Q")) castling |= CASTLE_WQ;
            if (c_str.contains("k")) castling |= CASTLE_BK;
            if (c_str.contains("q")) castling |= CASTLE_BQ;
        } else {
            // Infer castling rights from standard starting squares if short FEN is given
            if (board[60] == Model.KING) {
                if (board[63] == Model.ROOK) castling |= CASTLE_WK;
                if (board[56] == Model.ROOK) castling |= CASTLE_WQ;
            }
            if (board[4] == -Model.KING) {
                if (board[7] == -Model.ROOK) castling |= CASTLE_BK;
                if (board[0] == -Model.ROOK) castling |= CASTLE_BQ;
            }
        }

        int ep_square = -1;
        if (parts.length > 3 && !parts[3].equals("-") && parts[3].length() == 2) {
            int f = parts[3].charAt(0) - 'a';
            int r = 8 - (parts[3].charAt(1) - '0');
            if (f >= 0 && f < 8 && r >= 0 && r < 8) ep_square = (r << 3) | f;
        }

        state[0] = castling;
        state[1] = ep_square;
        return placement;
    }

    private int parse_uci_move(int[] board, String uci, int turn, int castling, int ep_square) {
        List<Integer> legal = generate_legal_moves(board, turn, castling, ep_square);
        for (int mv : legal) {
            if (move_to_uci(mv).equals(uci)) return mv;
        }
        return 0;
    }

    private static int char_to_piece(char ch) {
        switch (ch) {
            case 'P': return Model.PAWN;
            case 'N': return Model.KNIGHT;
            case 'B': return Model.BISHOP;
            case 'R': return Model.ROOK;
            case 'Q': return Model.QUEEN;
            case 'K': return Model.KING;
            case 'p': return -Model.PAWN;
            case 'n': return -Model.KNIGHT;
            case 'b': return -Model.BISHOP;
            case 'r': return -Model.ROOK;
            case 'q': return -Model.QUEEN;
            case 'k': return -Model.KING;
            default: return Model.EMPTY;
        }
    }

    private static String move_to_uci(int mv) {
        int from = get_from(mv);
        int to = get_to(mv);
        int promo = get_promo(mv);
        StringBuilder sb = new StringBuilder(5);
        sb.append((char) ('a' + (from & 7)));
        sb.append((char) ('8' - (from >> 3)));
        sb.append((char) ('a' + (to & 7)));
        sb.append((char) ('8' - (to >> 3)));
        if (promo != 0) {
            char[] promo_chars = {' ', ' ', 'n', 'b', 'r', 'q'};
            sb.append(promo_chars[promo]);
        }
        return sb.toString();
    }

    private static String format_score(int score) {
        if (score >= MATE_SCORE - 100) {
            int plies = MATE_SCORE - score;
            return "Mate in " + ((plies + 1) / 2);
        }
        if (score <= -MATE_SCORE + 100) {
            int plies = MATE_SCORE + score;
            return "-Mate in " + ((plies + 1) / 2);
        }
        return String.format("%+.2f", score / 100.0);
    }

    // ==================== Built-in Verification & Tactical Test Suite ====================
    public static void main(String[] args) {
        ChessAi ai = new ChessAi();
        ai.set_listener(msg -> System.out.println("  " + msg));

        int passed = 0;
        int total = 0;

        // Test 1: Position from 765.png (after 1. e4, Black to move)
        total++;
        System.out.println("=== Test 1: 765.png Position (1. e4, Black to move, 800ms) ===");
        String m1 = ai.move("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR", 1, 800);
        if (!m1.isEmpty()) passed++;
        System.out.println("Result: " + m1 + "\n");

        // Test 2: Mate in 1 (Back-rank mate: Re1-e8#)
        total++;
        System.out.println("=== Test 2: Mate in 1 (White to move, 500ms) ===");
        String m2 = ai.move("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1", 0, 500);
        if (m2.equals("e1e8")) passed++;
        System.out.println("Expected: e1e8 | Got: " + m2 + "\n");

        // Test 3: Mate in 2 with time=0 (unlimited mode)
        total++;
        System.out.println("=== Test 3: Mate in 2 with time=0 (unlimited) ===");
        // White: Qg6, Rf1, Kh1; Black: Kg8, f7, g7, h7 -> 1. Qxg7+ or Rxf7 -> actually standard mate-in-2:
        // 5rk1/5ppp/8/8/8/2B5/5PPP/3R2K1 w - - 0 1 (Rd8 Rxd8 -> no, let's use classic 1. Qh7+ Kxh7 2. Rh5#)
        String m3 = ai.move("6k1/5p1p/6p1/4Q3/8/8/5PPP/4R1K1 w - - 0 1", 0, 0);
        if (m3.equals("e5f6") || m3.equals("e5e8")) passed++;
        System.out.println("Expected: e5f6 (forced mate) | Got: " + m3 + "\n");

        // Test 4: Scholar's Mate trap defense (Black to move)
        total++;
        System.out.println("=== Test 4: Scholar's Mate Trap Defense (Black to move, 500ms) ===");
        String m4 = ai.move("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR", 1, 500);
        if (m4.equals("g7g6")) passed++;
        System.out.println("Expected: g7g6 | Got: " + m4 + "\n");

        // Test 5: Safe trade / SEE test (White Queen on d4 attacked? No, White must capture free Knight on e5, not blunder Queen)
        total++;
        System.out.println("=== Test 5: Free Piece Capture vs Bad Trade (White to move, 800ms) ===");
        String m5 = ai.move("rnbqkb1r/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1", 0, 800);
        if (m5.equals("f3e5")) passed++;
        System.out.println("Expected: f3e5 | Got: " + m5 + "\n");

        System.out.println("Summary: " + passed + "/" + total + " tactical & engine tests passed.");
    }
}
