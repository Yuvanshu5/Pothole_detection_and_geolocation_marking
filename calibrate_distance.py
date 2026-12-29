import argparse
import math
from statistics import mean


def main():
    parser = argparse.ArgumentParser(description="Calibrate metric depth from paired distances in meters.")
    parser.add_argument("--real", type=float, nargs="+", required=True)
    parser.add_argument("--predicted", type=float, nargs="+", required=True)
    args = parser.parse_args()

    if len(args.real) != len(args.predicted):
        parser.error("provide the same number of real and predicted distances")
    if any(not math.isfinite(value) or value <= 0 for value in args.real + args.predicted):
        parser.error("all distances must be finite and positive")

    pairs = list(zip(args.real, args.predicted))
    scale = mean(real / predicted for real, predicted in pairs)
    print(f"Average scale factor: {scale:.6f}")
    print(f"Raw MAE: {mean(abs(real - predicted) for real, predicted in pairs):.3f} m")
    print(f"Calibrated MAE: {mean(abs(real - scale * predicted) for real, predicted in pairs):.3f} m")


if __name__ == "__main__":
    main()
