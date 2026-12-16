# ChessAi Trainer & PvP Runner (`pro.chessai`)

Zero-dependency pure Java chess AI where **`data.json` is the model** and Java classes (`Model.java`, `ChessAi.java`) load and run it.

## Setup
- `engine/stockfish` contains the official Stockfish Android ARM64 universal binary (downloaded from the Stockfish release asset) for use in GitHub Actions ARM runners.
- Workflows also auto-download the same official binary if `engine/stockfish` is missing.

## GitHub Actions
1. Open **Actions -> Train Model -> Run workflow**.
   - `train.yml` runs on `ubuntu-24.04-arm`, trains `data.json` against Stockfish, and uploads `data.json` as an artifact.
2. `pvp.yml` automatically starts when `Train Model` completes (or can be run manually).
   - Downloads the latest trained `data.json` (when triggered by training), plays PvP matches against Stockfish, and uploads `data.json` + `pvp_match_logs.txt` as artifacts.

## Local (ARM64 Linux/Android)
```bash
mkdir -p out
javac -d out src/pro/chessai/*.java
./engine/stockfish bench 16 1 13 default depth 1 # optional smoke test
java -cp out pro.chessai.Trainer ./engine/stockfish data.json 12 80
java -cp out pro.chessai.PvpRunner ./engine/stockfish data.json pvp_match_logs.txt 250
```
