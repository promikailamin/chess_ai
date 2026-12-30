# chess-vision

Chess screenshot in, piece positions out. Three small CNNs, shipped as static INT8 ONNX.

1. **Locator** finds the board in the screenshot (then snaps to the grid lines).
2. **Square classifier** labels each of the 64 squares (empty + 12 pieces).
3. **Orientation reader** reads the rank digits to tell which side is at the bottom.

All training data is rendered on the fly from `assets/` with random positions, highlights,
arrows, move dots, coordinates, surrounding UI, rescaling and JPEG noise.

## Train on GitHub

A push to `main` that changes the code starts **Actions → train**. **Run workflow** lets you change steps.
Download the `chess-vision-models` artifact and unzip it into the project root.

The board and piece images are not stored here. The workflow downloads them from
`GiorgioMegrelli/chess.com-boards-and-pieces` at a pinned commit. To train locally, copy its
`boards/` and `pieces/` folders into `assets/`.

Standard runners are CPU-only; each training stage has a time cap so the job stays under
GitHub's 6-hour limit. Private repositories use your Actions minutes.

## Use

    pip install -r requirements-infer.txt
    python predict.py screenshot.png
    python predict.py screenshot.png --fen --orientation black

Output: `{"a1": "wr", "e8": "bk", ...}` (empty squares are omitted).

## Accuracy

The run summary shows FP32 and INT8 results. The job fails if INT8 is below 99.9% per square
or 95% exact boards on synthetic screenshots (the artifact is still uploaded).

- Synthetic scores use the same themes as training. Add real screenshots to `real_tests/`.
- To measure unseen themes, run the workflow with `holdout` = e.g. `neo_wood,glass,club`.
- Themes from other sites may fail; add their PNGs under `assets/` and retrain.
- Without visible coordinates, orientation is a guess and can be wrong in endgames.
- Not supported: photos of physical boards, angled views, pieces being dragged.
