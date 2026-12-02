"""Run the baseline, G9, or both from scratch."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--baseline", action="store_true", help="Run only CMVA-GS")
    group.add_argument("--g9", action="store_true", help="Run only G9")
    parser.add_argument("--smoke", action="store_true", help="Run a small diagnostic experiment")
    parser.add_argument("--mic", type=Path, default=Path("MIC.csv"))
    parser.add_argument("--socialchem", type=Path, default=Path("social-chem-101.v1.0.tsv"))
    parser.add_argument("--output", type=Path, default=None, help="New directory for generated results")
    args = parser.parse_args()

    from common import SEED, load_mic, load_socialchem, sample_splits
    from transformers import set_seed

    output = args.output or Path("runs/smoke" if args.smoke else "runs/full")
    tasks = (["baseline"] if args.baseline else ["g9"] if args.g9 else ["baseline", "g9"])
    for task in tasks:
        if (output / task).exists():
            parser.error(f"Output already exists: {output / task}. Choose a new --output directory.")
    mic = load_mic(args.mic)
    socialchem = load_socialchem(args.socialchem)
    if args.smoke:
        socialchem = socialchem.sample(frac=0.02, random_state=SEED)

    if "baseline" in tasks:
        import baseline

        set_seed(SEED)
        rows = sample_splits(mic, 256, 100, 100) if args.smoke else sample_splits(mic)
        baseline.run(rows, socialchem, output / "baseline", smoke=args.smoke)
    if "g9" in tasks:
        import g9

        set_seed(SEED)
        g9.run(mic, socialchem, output / "g9", smoke=args.smoke)


if __name__ == "__main__":
    main()
