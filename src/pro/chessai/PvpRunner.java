package pro.chessai;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.nio.charset.StandardCharsets;

/**
 * PvpRunner - Loads the latest {@code data.json} into {@link Model} and plays
 * PvP matches between {@link ChessAi} and Stockfish ARM64, saving full logs to {@code pvp_match_logs.txt}.
 */
public class PvpRunner {

    public static void main(String[] args) throws Exception {
        String sf_path = args.length > 0 ? args[0] : "./engine/stockfish";
        String data_path = args.length > 1 ? args[1] : "data.json";
        String log_path = args.length > 2 ? args[2] : "pvp_match_logs.txt";
        int movetime_ms = args.length > 3 ? Integer.parseInt(args[3]) : 250;

        File data_file = new File(data_path);
        Model model = Model.from_file(data_file);
        ChessAi ai = new ChessAi(model);

        File sf_bin = new File(sf_path);
        if (!sf_bin.exists()) {
            System.err.println("[PvpRunner] Stockfish binary not found at: " + sf_bin.getAbsolutePath());
            System.exit(1);
        }
        sf_bin.setExecutable(true);

        StringBuilder match_log = new StringBuilder();
        ai.set_listener(msg -> {
            match_log.append("  ").append(msg).append("\n");
        });

        match_log.append("=== ChessAi (data.json v").append(model.version)
                 .append(", trained_positions=").append(model.trained_positions)
                 .append(") vs Stockfish ===\n");

        String[] start_fens = {
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR",
            "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR",
            "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R",
            "rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR"
        };

        int ai_wins = 0, sf_wins = 0, draws = 0;

        Process proc = new ProcessBuilder(sf_bin.getAbsolutePath()).redirectErrorStream(true).start();
        BufferedWriter sf_in = new BufferedWriter(new OutputStreamWriter(proc.getOutputStream()));
        BufferedReader sf_out = new BufferedReader(new InputStreamReader(proc.getInputStream()));
        sf_in.write("uci\nisready\n");
        sf_in.flush();
        String line;
        while ((line = sf_out.readLine()) != null && !line.contains("readyok")) {}

        for (int g = 0; g < start_fens.length; g++) {
            boolean ai_is_white = (g % 2 == 0);
            String fen = start_fens[g];
            int turn = 0;
            match_log.append(String.format("%n--- Game %d | ChessAi=%s | Start=%s ---%n",
                    g + 1, ai_is_white ? "White" : "Black", fen));

            String result = "Draw/MaxPlies";
            for (int ply = 0; ply < 80; ply++) {
                boolean ai_turn = (turn == 0 && ai_is_white) || (turn == 1 && !ai_is_white);
                String mv;
                if (ai_turn) {
                    mv = ai.move(fen, turn, movetime_ms);
                    if (mv.isEmpty()) {
                        result = "Stockfish wins (ChessAi has no legal moves)";
                        sf_wins++;
                        break;
                    }
                } else {
                    String full_fen = fen + (turn == 0 ? " w - - 0 1" : " b - - 0 1");
                    sf_in.write("position fen " + full_fen + "\ngo movetime " + movetime_ms + "\n");
                    sf_in.flush();
                    mv = "";
                    while ((line = sf_out.readLine()) != null) {
                        if (line.startsWith("bestmove ")) {
                            String[] parts = line.split("\\s+");
                            if (parts.length >= 2) mv = parts[1];
                            break;
                        }
                    }
                    if (mv.isEmpty() || mv.equals("(none)")) {
                        result = "ChessAi wins (Stockfish has no legal moves)";
                        ai_wins++;
                        break;
                    }
                }
                match_log.append(String.format("Ply %2d (%s): %s%n",
                        ply + 1, ai_turn ? "ChessAi" : "Stockfish", mv));
                fen = apply_uci(fen, mv);
                turn = 1 - turn;
            }
            if (result.equals("Draw/MaxPlies")) draws++;
            match_log.append("Game ").append(g + 1).append(" Result: ").append(result).append("\n");
        }

        sf_in.write("quit\n");
        sf_in.flush();
        proc.destroy();

        match_log.append(String.format("%n=== Final Match Summary: ChessAi=%d | Stockfish=%d | Draws=%d ===%n",
                ai_wins, sf_wins, draws));

        try (OutputStreamWriter w = new OutputStreamWriter(new FileOutputStream(log_path), StandardCharsets.UTF_8)) {
            w.write(match_log.toString());
        }
        System.out.println(match_log.toString());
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
