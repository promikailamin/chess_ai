"""python predict.py screenshot.png [--fen] [--orientation white|black]"""
import argparse
import json
import sys

from chessvision.infer import Predictor

ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("--models", default="models")
ap.add_argument("--precision", default="int8", choices=["int8", "fp32"])
ap.add_argument("--orientation", default="auto", choices=["auto", "white", "black"])
ap.add_argument("--fen", action="store_true", help="print FEN placement instead of JSON")
a = ap.parse_args()

res = Predictor(a.models, a.precision).predict(a.image, a.orientation)
print(res["fen"] if a.fen else json.dumps(res["pieces"]))
# Warnings go to stderr so stdout holds only the positions.
if res["orientation_source"] == "guess":
    print("warning: orientation was guessed; use --orientation to force it", file=sys.stderr)
if res["min_confidence"] < .8:
    print(f"warning: low confidence ({res['min_confidence']:.2f})", file=sys.stderr)
