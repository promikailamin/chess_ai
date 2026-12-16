package pro.chessai;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Model - Pure Java chess evaluation model backed by {@code data.json}.
 * Loads all weights, piece-square tables, and opening/trap knowledge from {@code data.json}
 * with zero external JSON libraries (works in both Android APK and GitHub Actions CLI).
 */
public class Model {

    public static final int EMPTY = 0;
    public static final int PAWN = 1;
    public static final int KNIGHT = 2;
    public static final int BISHOP = 3;
    public static final int ROOK = 4;
    public static final int QUEEN = 5;
    public static final int KING = 6;

    private static final int[] PHASE_WEIGHT = {0, 0, 1, 1, 2, 4, 0};
    private static final int MAX_PHASE = 24;

    public int version = 1;
    public int trained_games = 0;
    public int trained_positions = 0;

    public int[] mg_value = {0, 82, 337, 365, 477, 1025, 20000};
    public int[] eg_value = {0, 94, 281, 297, 512, 936, 20000};
    public int[] see_value = {0, 100, 320, 330, 500, 900, 20000};

    public int bishop_pair_mg = 30;
    public int bishop_pair_eg = 48;
    public int defended_bonus = 8;
    public int undefended_penalty = 14;
    public int pawn_attack_penalty = 28;
    public int king_shield_bonus = 14;
    public int doubled_pawn_penalty = 14;
    public int isolated_pawn_penalty = 12;

    public int[] mg_pawn_pst = new int[64];
    public int[] eg_pawn_pst = new int[64];
    public int[] mg_knight_pst = new int[64];
    public int[] eg_knight_pst = new int[64];
    public int[] mg_bishop_pst = new int[64];
    public int[] eg_bishop_pst = new int[64];
    public int[] mg_rook_pst = new int[64];
    public int[] eg_rook_pst = new int[64];
    public int[] mg_queen_pst = new int[64];
    public int[] eg_queen_pst = new int[64];
    public int[] mg_king_pst = new int[64];
    public int[] eg_king_pst = new int[64];

    public final Map<String, String[]> opening_trap_book = new HashMap<>();

    public Model() {
        // Attempt to auto-load data.json from working directory if present
        File default_file = new File("data.json");
        if (default_file.exists()) {
            try {
                load_from_file(default_file);
            } catch (IOException ignored) {
            }
        }
    }

    public static Model from_file(File file) throws IOException {
        Model m = new Model();
        m.load_from_file(file);
        return m;
    }

    public static Model from_stream(InputStream is) throws IOException {
        Model m = new Model();
        m.load_from_stream(is);
        return m;
    }

    public void load_from_file(File file) throws IOException {
        try (FileInputStream fis = new FileInputStream(file)) {
            load_from_stream(fis);
        }
    }

    public void load_from_stream(InputStream is) throws IOException {
        StringBuilder sb = new StringBuilder();
        try (BufferedReader br = new BufferedReader(new InputStreamReader(is, StandardCharsets.UTF_8))) {
            String line;
            while ((line = br.readLine()) != null) {
                sb.append(line).append('\n');
            }
        }
        load_from_json(sb.toString());
    }

    public void load_from_json(String json) {
        version = parse_int_field(json, "version", version);
        trained_games = parse_int_field(json, "trained_games", trained_games);
        trained_positions = parse_int_field(json, "trained_positions", trained_positions);

        bishop_pair_mg = parse_int_field(json, "bishop_pair_mg", bishop_pair_mg);
        bishop_pair_eg = parse_int_field(json, "bishop_pair_eg", bishop_pair_eg);
        defended_bonus = parse_int_field(json, "defended_bonus", defended_bonus);
        undefended_penalty = parse_int_field(json, "undefended_penalty", undefended_penalty);
        pawn_attack_penalty = parse_int_field(json, "pawn_attack_penalty", pawn_attack_penalty);
        king_shield_bonus = parse_int_field(json, "king_shield_bonus", king_shield_bonus);
        doubled_pawn_penalty = parse_int_field(json, "doubled_pawn_penalty", doubled_pawn_penalty);
        isolated_pawn_penalty = parse_int_field(json, "isolated_pawn_penalty", isolated_pawn_penalty);

        mg_value = parse_int_array(json, "mg_value", mg_value);
        eg_value = parse_int_array(json, "eg_value", eg_value);
        see_value = parse_int_array(json, "see_value", see_value);

        mg_pawn_pst = parse_int_array(json, "mg_pawn_pst", mg_pawn_pst);
        eg_pawn_pst = parse_int_array(json, "eg_pawn_pst", eg_pawn_pst);
        mg_knight_pst = parse_int_array(json, "mg_knight_pst", mg_knight_pst);
        eg_knight_pst = parse_int_array(json, "eg_knight_pst", eg_knight_pst);
        mg_bishop_pst = parse_int_array(json, "mg_bishop_pst", mg_bishop_pst);
        eg_bishop_pst = parse_int_array(json, "eg_bishop_pst", eg_bishop_pst);
        mg_rook_pst = parse_int_array(json, "mg_rook_pst", mg_rook_pst);
        eg_rook_pst = parse_int_array(json, "eg_rook_pst", eg_rook_pst);
        mg_queen_pst = parse_int_array(json, "mg_queen_pst", mg_queen_pst);
        eg_queen_pst = parse_int_array(json, "eg_queen_pst", eg_queen_pst);
        mg_king_pst = parse_int_array(json, "mg_king_pst", mg_king_pst);
        eg_king_pst = parse_int_array(json, "eg_king_pst", eg_king_pst);

        parse_opening_book(json);
    }

    public void save_to_file(File file) throws IOException {
        StringBuilder sb = new StringBuilder();
        sb.append("{\n");
        sb.append("  \"version\": ").append(version).append(",\n");
        sb.append("  \"trained_games\": ").append(trained_games).append(",\n");
        sb.append("  \"trained_positions\": ").append(trained_positions).append(",\n");
        append_array(sb, "mg_value", mg_value, 7);
        append_array(sb, "eg_value", eg_value, 7);
        append_array(sb, "see_value", see_value, 7);
        sb.append("  \"bishop_pair_mg\": ").append(bishop_pair_mg).append(",\n");
        sb.append("  \"bishop_pair_eg\": ").append(bishop_pair_eg).append(",\n");
        sb.append("  \"defended_bonus\": ").append(defended_bonus).append(",\n");
        sb.append("  \"undefended_penalty\": ").append(undefended_penalty).append(",\n");
        sb.append("  \"pawn_attack_penalty\": ").append(pawn_attack_penalty).append(",\n");
        sb.append("  \"king_shield_bonus\": ").append(king_shield_bonus).append(",\n");
        sb.append("  \"doubled_pawn_penalty\": ").append(doubled_pawn_penalty).append(",\n");
        sb.append("  \"isolated_pawn_penalty\": ").append(isolated_pawn_penalty).append(",\n");
        append_array(sb, "mg_pawn_pst", mg_pawn_pst, 8);
        append_array(sb, "eg_pawn_pst", eg_pawn_pst, 8);
        append_array(sb, "mg_knight_pst", mg_knight_pst, 8);
        append_array(sb, "eg_knight_pst", eg_knight_pst, 8);
        append_array(sb, "mg_bishop_pst", mg_bishop_pst, 8);
        append_array(sb, "eg_bishop_pst", eg_bishop_pst, 8);
        append_array(sb, "mg_rook_pst", mg_rook_pst, 8);
        append_array(sb, "eg_rook_pst", eg_rook_pst, 8);
        append_array(sb, "mg_queen_pst", mg_queen_pst, 8);
        append_array(sb, "eg_queen_pst", eg_queen_pst, 8);
        append_array(sb, "mg_king_pst", mg_king_pst, 8);
        append_array(sb, "eg_king_pst", eg_king_pst, 8);
        sb.append("  \"opening_trap_book\": {\n");
        int idx = 0;
        for (Map.Entry<String, String[]> entry : opening_trap_book.entrySet()) {
            sb.append("    \"").append(escape_json(entry.getKey())).append("\": [\"")
              .append(escape_json(entry.getValue()[0])).append("\", \"")
              .append(escape_json(entry.getValue()[1])).append("\"]");
            if (++idx < opening_trap_book.size()) sb.append(",");
            sb.append("\n");
        }
        sb.append("  }\n");
        sb.append("}\n");

        try (OutputStreamWriter writer = new OutputStreamWriter(new FileOutputStream(file), StandardCharsets.UTF_8)) {
            writer.write(sb.toString());
        }
    }

    private void append_array(StringBuilder sb, String name, int[] arr, int per_line) {
        sb.append("  \"").append(name).append("\": [");
        for (int i = 0; i < arr.length; i++) {
            if (per_line == 8 && i % 8 == 0) sb.append("\n    ");
            sb.append(arr[i]);
            if (i + 1 < arr.length) sb.append(", ");
        }
        if (per_line == 8) sb.append("\n  ");
        sb.append("],\n");
    }

    private static String escape_json(String s) {
        return s.replace("\\", "\\\\").replace("\"", "\\\"");
    }

    private int parse_int_field(String json, String key, int fallback) {
        Pattern p = Pattern.compile("\"" + Pattern.quote(key) + "\"\\s*:\\s*(-?\\d+)");
        Matcher m = p.matcher(json);
        return m.find() ? Integer.parseInt(m.group(1)) : fallback;
    }

    private int[] parse_int_array(String json, String key, int[] fallback) {
        Pattern p = Pattern.compile("\"" + Pattern.quote(key) + "\"\\s*:\\s*\\[([^\\]]*)\\]");
        Matcher m = p.matcher(json);
        if (!m.find()) return fallback;
        String[] parts = m.group(1).trim().split(",");
        List<Integer> vals = new ArrayList<>(parts.length);
        for (String part : parts) {
            String t = part.trim();
            if (!t.isEmpty()) vals.add(Integer.parseInt(t));
        }
        int[] out = new int[vals.size()];
        for (int i = 0; i < vals.size(); i++) out[i] = vals.get(i);
        return out;
    }

    private void parse_opening_book(String json) {
        Pattern block = Pattern.compile("\"opening_trap_book\"\\s*:\\s*\\{([^}]*)\\}");
        Matcher bm = block.matcher(json);
        if (!bm.find()) return;
        opening_trap_book.clear();
        Pattern entry = Pattern.compile("\"([^\"]+)\"\\s*:\\s*\\[\\s*\"([^\"]+)\"\\s*,\\s*\"([^\"]+)\"\\s*\\]");
        Matcher em = entry.matcher(bm.group(1));
        while (em.find()) {
            opening_trap_book.put(em.group(1), new String[]{em.group(2), em.group(3)});
        }
    }

    public String[] check_book_or_trap(String fen_placement, int turn) {
        return opening_trap_book.get(fen_placement + "|" + turn);
    }

    public int evaluate(int[] board, int turn) {
        int mg_score = 0;
        int eg_score = 0;
        int phase = 0;
        int white_bishops = 0;
        int black_bishops = 0;
        int white_king_sq = -1;
        int black_king_sq = -1;

        for (int sq = 0; sq < 64; sq++) {
            int p = board[sq];
            if (p == EMPTY) continue;
            int abs_p = Math.abs(p);
            phase += PHASE_WEIGHT[abs_p];

            int pst_idx = (p > 0) ? sq : ((7 - (sq >> 3)) << 3) | (sq & 7);
            int mg_pst = get_pst(abs_p, pst_idx, true);
            int eg_pst = get_pst(abs_p, pst_idx, false);

            if (p > 0) {
                mg_score += mg_value[abs_p] + mg_pst;
                eg_score += eg_value[abs_p] + eg_pst;
                if (abs_p == BISHOP) white_bishops++;
                if (abs_p == KING) white_king_sq = sq;
            } else {
                mg_score -= mg_value[abs_p] + mg_pst;
                eg_score -= eg_value[abs_p] + eg_pst;
                if (abs_p == BISHOP) black_bishops++;
                if (abs_p == KING) black_king_sq = sq;
            }
        }

        if (white_bishops >= 2) { mg_score += bishop_pair_mg; eg_score += bishop_pair_eg; }
        if (black_bishops >= 2) { mg_score -= bishop_pair_mg; eg_score -= bishop_pair_eg; }

        int safety_score = evaluate_protection_and_safety(board, white_king_sq, black_king_sq);
        mg_score += safety_score;
        eg_score += safety_score / 2;

        int pawn_score = evaluate_pawn_structure(board);
        mg_score += pawn_score;
        eg_score += (pawn_score * 3) / 2;

        int clamped_phase = Math.min(phase, MAX_PHASE);
        int eval = (mg_score * clamped_phase + eg_score * (MAX_PHASE - clamped_phase)) / MAX_PHASE;
        return (turn == 0) ? eval : -eval;
    }

    private int evaluate_protection_and_safety(int[] board, int white_king_sq, int black_king_sq) {
        int score = 0;
        for (int sq = 0; sq < 64; sq++) {
            int p = board[sq];
            if (p == EMPTY || Math.abs(p) == KING) continue;
            boolean is_white = p > 0;
            int abs_p = Math.abs(p);

            if (is_defended_by_pawn_or_minor(board, sq, is_white)) {
                score += is_white ? defended_bonus : -defended_bonus;
            } else if (abs_p >= KNIGHT) {
                score += is_white ? -undefended_penalty : undefended_penalty;
            }

            if (is_attacked_by_pawn(board, sq, !is_white) && abs_p >= KNIGHT) {
                score += is_white ? -pawn_attack_penalty : pawn_attack_penalty;
            }
        }
        if (white_king_sq >= 0 && (white_king_sq >> 3) >= 6) {
            score += count_pawn_shield(board, white_king_sq, true) * king_shield_bonus;
        }
        if (black_king_sq >= 0 && (black_king_sq >> 3) <= 1) {
            score -= count_pawn_shield(board, black_king_sq, false) * king_shield_bonus;
        }
        return score;
    }

    private int count_pawn_shield(int[] board, int king_sq, boolean is_white) {
        int kr = king_sq >> 3, kf = king_sq & 7;
        int front_r = is_white ? kr - 1 : kr + 1;
        if (front_r < 0 || front_r > 7) return 0;
        int target_pawn = is_white ? PAWN : -PAWN;
        int shield = 0;
        for (int df = -1; df <= 1; df++) {
            int f = kf + df;
            if (f >= 0 && f < 8 && board[(front_r << 3) | f] == target_pawn) shield++;
        }
        return shield;
    }

    private int evaluate_pawn_structure(int[] board) {
        int[] white_files = new int[8], black_files = new int[8];
        int score = 0;
        for (int sq = 0; sq < 64; sq++) {
            if (board[sq] == PAWN) white_files[sq & 7]++;
            else if (board[sq] == -PAWN) black_files[sq & 7]++;
        }
        for (int f = 0; f < 8; f++) {
            if (white_files[f] > 1) score -= doubled_pawn_penalty * (white_files[f] - 1);
            if (black_files[f] > 1) score += doubled_pawn_penalty * (black_files[f] - 1);
            if (white_files[f] > 0) {
                boolean isolated = (f == 0 || white_files[f - 1] == 0) && (f == 7 || white_files[f + 1] == 0);
                if (isolated) score -= isolated_pawn_penalty;
            }
            if (black_files[f] > 0) {
                boolean isolated = (f == 0 || black_files[f - 1] == 0) && (f == 7 || black_files[f + 1] == 0);
                if (isolated) score += isolated_pawn_penalty;
            }
        }
        return score;
    }

    public int see_capture(int[] board, int from, int to) {
        int attacker = board[from], victim = board[to];
        if (attacker == EMPTY || victim == EMPTY) return 0;
        int gain = see_value[Math.abs(victim)];
        if (is_defended_by_pawn_or_minor(board, to, !(attacker > 0))) {
            gain -= see_value[Math.abs(attacker)];
        }
        return gain;
    }

    public String analyze_position_safety(int[] board, int turn) {
        boolean is_white = (turn == 0);
        int hanging = 0, defended = 0;
        for (int sq = 0; sq < 64; sq++) {
            int p = board[sq];
            if (p == EMPTY || (p > 0) != is_white || Math.abs(p) == KING || Math.abs(p) == PAWN) continue;
            if (is_defended_by_pawn_or_minor(board, sq, is_white)) defended++;
            else hanging++;
        }
        return String.format("[Model] Piece safety check: %d defended major/minor, %d undefended.", defended, hanging);
    }

    private boolean is_attacked_by_pawn(int[] board, int sq, boolean by_white) {
        int r = sq >> 3, f = sq & 7, pr = by_white ? r + 1 : r - 1;
        if (pr < 0 || pr > 7) return false;
        int pawn = by_white ? PAWN : -PAWN;
        return (f > 0 && board[(pr << 3) | (f - 1)] == pawn) || (f < 7 && board[(pr << 3) | (f + 1)] == pawn);
    }

    private boolean is_defended_by_pawn_or_minor(int[] board, int sq, boolean by_white) {
        if (is_attacked_by_pawn(board, sq, by_white)) return true;
        int r = sq >> 3, f = sq & 7;
        int knight = by_white ? KNIGHT : -KNIGHT;
        int[] kr = {-2, -2, -1, -1, 1, 1, 2, 2}, kf = {-1, 1, -2, 2, -2, 2, -1, 1};
        for (int i = 0; i < 8; i++) {
            int nr = r + kr[i], nf = f + kf[i];
            if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8 && board[(nr << 3) | nf] == knight) return true;
        }
        int bishop = by_white ? BISHOP : -BISHOP, queen = by_white ? QUEEN : -QUEEN;
        int[] dr = {-1, -1, 1, 1}, df = {-1, 1, -1, 1};
        for (int d = 0; d < 4; d++) {
            int nr = r + dr[d], nf = f + df[d];
            while (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) {
                int p = board[(nr << 3) | nf];
                if (p != EMPTY) {
                    if (p == bishop || p == queen) return true;
                    break;
                }
                nr += dr[d]; nf += df[d];
            }
        }
        return false;
    }

    private int get_pst(int abs_piece, int idx, boolean mg) {
        switch (abs_piece) {
            case PAWN: return mg ? mg_pawn_pst[idx] : eg_pawn_pst[idx];
            case KNIGHT: return mg ? mg_knight_pst[idx] : eg_knight_pst[idx];
            case BISHOP: return mg ? mg_bishop_pst[idx] : eg_bishop_pst[idx];
            case ROOK: return mg ? mg_rook_pst[idx] : eg_rook_pst[idx];
            case QUEEN: return mg ? mg_queen_pst[idx] : eg_queen_pst[idx];
            case KING: return mg ? mg_king_pst[idx] : eg_king_pst[idx];
            default: return 0;
        }
    }
}
