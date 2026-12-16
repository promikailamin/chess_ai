package pro.chessai;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.util.ArrayList;
import java.util.List;

/**
 * Trainer - Trains {@code data.json} using Stockfish UCI evaluations and best-move knowledge.
 * Generates diverse game positions, queries Stockfish for target centipawn scores,
 * optimizes evaluation weights in {@link Model} to minimize Texel-style MSE,
 * and saves the refined {@code data.json}.
 */
public class Trainer {

    private static class Sample {
        final int[] board;
        final int turn;
        final double target_wdl; // Stockfish sigmoid(cp)

        Sample(int[] board, int turn, double target_wdl) {
            this.board = board;
            this.turn = turn;
            this.target_wdl = target_wdl;
        }
    }

    public static void main(String[] args) throws Exception {
        String sf_path = args.length > 0 ? args[0] : "./engine/stockfish";
        String data_path = args.length > 1 ? args[1] : "data.json";
        int games_to_play = args.length > 2 ? Integer.parseInt(args[2]) : 12;
        int sf_movetime_ms = args.length > 3 ? Integer.parseInt(args[3]) : 80;

        File data_file = new File(data_path);
        Model model = data_file.exists() ? Model.from_file(data_file) : new Model();
        File sf_bin = new File(sf_path);

        if (!sf_bin.exists()) {
            System.err.println("[Trainer] Stockfish binary not found at: " + sf_bin.getAbsolutePath());
            System.exit(1);
        }
        sf_bin.setExecutable(true);

        System.out.println("[Trainer] Starting training against Stockfish: " + sf_bin.getAbsolutePath());
        System.out.println("[Trainer] Loaded data.json (version=" + model.version + ", trained_positions=" + model.trained_positions + ")");

        List<Sample> samples = collect_stockfish_samples(sf_bin, model, games_to_play, sf_movetime_ms);
        System.out.println("[Trainer] Collected " + samples.size() + " Stockfish-labeled positions.");

        if (!samples.isEmpty()) {
            double before_loss = compute_loss(model, samples);
            tune_parameters(model, samples);
            double after_loss = compute_loss(model, samples);
            model.version += 1;
            model.trained_games += games_to_play;
            model.trained_positions += samples.size();
            System.out.printf("[Trainer] Texel MSE loss: %.6f -> %.6f%n", before_loss, after_loss);
        }

        model.save_to_file(data_file);
        System.out.println("[Trainer] Saved refined model to " + data_file.getAbsolutePath());
    }

    private static List<Sample> collect_stockfish_samples(File sf_bin, Model model, int games, int movetime_ms) throws Exception {
        List<Sample> samples = new ArrayList<>();
        ChessAi ai = new ChessAi(model);

        String[] openings = {
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR",
            "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR",
            "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR",
            "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R",
            "rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR",
            "r2q1rk1/ppp2ppp/2np1n2/2b1p1B1/2B1P1b1/2NP1N2/PPP2PPP/R2Q1RK1"
        };

        Process proc = new ProcessBuilder(sf_bin.getAbsolutePath()).redirectErrorStream(true).start();
        BufferedWriter writer = new BufferedWriter(new OutputStreamWriter(proc.getOutputStream()));
        BufferedReader reader = new BufferedReader(new InputStreamReader(proc.getInputStream()));

        writer.write("uci\nsetoption name Threads value 2\nisready\n");
        writer.flush();
        wait_for(reader, "readyok");

        for (int g = 0; g < games; g++) {
            String fen = openings[g % openings.length];
            int turn = (g % 2);
            for (int ply = 0; ply < 24; ply++) {
                String full_fen = fen + (turn == 0 ? " w - - 0 1" : " b - - 0 1");
                writer.write("position fen " + full_fen + "\n");
                writer.write("go movetime " + movetime_ms + "\n");
                writer.flush();

                int cp = 0;
                String sf_move = "";
                String line;
                while ((line = reader.readLine()) != null) {
                    if (line.contains("score cp ")) {
                        String[] tok = line.split("score cp ");
                        if (tok.length > 1) {
                            cp = Integer.parseInt(tok[1].trim().split("\\s+")[0]);
                        }
                    } else if (line.contains("score mate ")) {
                        String[] tok = line.split("score mate ");
                        if (tok.length > 1) {
                            int m = Integer.parseInt(tok[1].trim().split("\\s+")[0]);
                            cp = (m > 0) ? 1500 : -1500;
                        }
                    } else if (line.startsWith("bestmove ")) {
                        String[] parts = line.split("\\s+");
                        if (parts.length >= 2) sf_move = parts[1];
                        break;
                    }
                }

                if (sf_move.isEmpty() || sf_move.equals("(none)")) break;
                int[] board = fen_to_board(fen);
                samples.add(new Sample(board, turn, sigmoid(cp)));

                // Mix ChessAi moves and Stockfish moves to explore realistic mistakes and traps
                String chosen = (ply % 2 == 0) ? ai.move(fen, turn, Math.max(40, movetime_ms)) : sf_move;
                if (chosen.isEmpty()) break;
                fen = apply_uci(fen, chosen);
                turn = 1 - turn;
            }
        }

        writer.write("quit\n");
        writer.flush();
        proc.destroy();
        return samples;
    }

    private static void tune_parameters(Model model, List<Sample> samples) {
        double best_loss = compute_loss(model, samples);
        int[] steps = {12, 6, 3, 1};

        for (int step : steps) {
            boolean improved = true;
            while (improved) {
                improved = false;
                // Tune piece values (P, N, B, R, Q)
                for (int p = 1; p <= 5; p++) {
                    for (int dir : new int[]{step, -step}) {
                        model.mg_value[p] += dir;
                        double l = compute_loss(model, samples);
                        if (l < best_loss) { best_loss = l; improved = true; }
                        else model.mg_value[p] -= dir;

                        model.eg_value[p] += dir;
                        l = compute_loss(model, samples);
                        if (l < best_loss) { best_loss = l; improved = true; }
                        else model.eg_value[p] -= dir;
                    }
                }
                // Tune safety & positional bonuses
                int[] scalar_vals = {
                    model.bishop_pair_mg, model.bishop_pair_eg, model.defended_bonus,
                    model.undefended_penalty, model.pawn_attack_penalty,
                    model.king_shield_bonus, model.doubled_pawn_penalty, model.isolated_pawn_penalty
                };
                for (int idx = 0; idx < scalar_vals.length; idx++) {
                    for (int dir : new int[]{step, -step}) {
                        if (scalar_vals[idx] + dir < 0) continue;
                        set_scalar(model, idx, scalar_vals[idx] + dir);
                        double l = compute_loss(model, samples);
                        if (l < best_loss) {
                            best_loss = l;
                            scalar_vals[idx] += dir;
                            improved = true;
                        } else {
                            set_scalar(model, idx, scalar_vals[idx]);
                        }
                    }
                }
            }
        }
    }

    private static void set_scalar(Model m, int idx, int val) {
        switch (idx) {
            case 0: m.bishop_pair_mg = val; break;
            case 1: m.bishop_pair_eg = val; break;
            case 2: m.defended_bonus = val; break;
            case 3: m.undefended_penalty = val; break;
            case 4: m.pawn_attack_penalty = val; break;
            case 5: m.king_shield_bonus = val; break;
            case 6: m.doubled_pawn_penalty = val; break;
            case 7: m.isolated_pawn_penalty = val; break;
        }
    }

    private static double compute_loss(Model model, List<Sample> samples) {
        double sum = 0.0;
        for (Sample s : samples) {
            int eval = model.evaluate(s.board, s.turn);
            double pred = sigmoid(eval);
            double diff = pred - s.target_wdl;
            sum += diff * diff;
        }
        return sum / Math.max(1, samples.size());
    }

    private static double sigmoid(double cp) {
        return 1.0 / (1.0 + Math.exp(-cp / 400.0));
    }

    private static void wait_for(BufferedReader reader, String token) throws Exception {
        String line;
        while ((line = reader.readLine()) != null) {
            if (line.contains(token)) break;
        }
    }

    private static int[] fen_to_board(String fen) {
        int[] b = new int[64];
        String[] ranks = fen.split(" ")[0].split("/");
        for (int r = 0; r < 8; r++) {
            int f = 0;
            for (char ch : ranks[r].toCharArray()) {
                if (ch >= '1' && ch <= '8') f += (ch - '0');
                else {
                    switch (ch) {
                        case 'P': b[(r << 3) | f] = 1; break;
                        case 'N': b[(r << 3) | f] = 2; break;
                        case 'B': b[(r << 3) | f] = 3; break;
                        case 'R': b[(r << 3) | f] = 4; break;
                        case 'Q': b[(r << 3) | f] = 5; break;
                        case 'K': b[(r << 3) | f] = 6; break;
                        case 'p': b[(r << 3) | f] = -1; break;
                        case 'n': b[(r << 3) | f] = -2; break;
                        case 'b': b[(r << 3) | f] = -3; break;
                        case 'r': b[(r << 3) | f] = -4; break;
                        case 'q': b[(r << 3) | f] = -5; break;
                        case 'k': b[(r << 3) | f] = -6; break;
                    }
                    f++;
                }
            }
        }
        return b;
    }

    private static String apply_uci(String fen, String uci) {
        char[][] b = new char[8][8];
        String[] ranks = fen.split(" ")[0].split("/");
        for (int r = 0; r < 8; r++) {
            int f = 0;
            for (char ch : ranks[r].toCharArray()) {
                if (ch >= '1' && ch <= '8') {
                    for (int k = 0; k < ch - '0'; k++) b[r][f++] = '.';
                } else b[r][f++] = ch;
            }
        }
        int ff = uci.charAt(0) - 'a', fr = 8 - (uci.charAt(1) - '0');
        int tf = uci.charAt(2) - 'a', tr = 8 - (uci.charAt(3) - '0');
        char p = b[fr][ff];
        b[fr][ff] = '.';
        if (uci.length() == 5) {
            char pr = uci.charAt(4);
            p = Character.isUpperCase(p) ? Character.toUpperCase(pr) : Character.toLowerCase(pr);
        }
        b[tr][tf] = p;
        StringBuilder sb = new StringBuilder();
        for (int r = 0; r < 8; r++) {
            int emp = 0;
            for (int c = 0; c < 8; c++) {
                if (b[r][c] == '.') emp++;
                else {
                    if (emp > 0) { sb.append(emp); emp = 0; }
                    sb.append(b[r][c]);
                }
            }
            if (emp > 0) sb.append(emp);
            if (r < 7) sb.append('/');
        }
        return sb.toString();
    }
}
