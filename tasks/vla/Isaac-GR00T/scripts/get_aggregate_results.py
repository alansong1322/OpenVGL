"""Summarize one or more GR00T evaluation checkpoints."""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", help="Checkpoint directories with evaluation results")
    args = parser.parse_args()

    from gr00t.eval.get_eval_stats import compute_stats

    for checkpoint in args.checkpoints:
        print(checkpoint)
        compute_stats(checkpoint)


if __name__ == "__main__":
    main()
