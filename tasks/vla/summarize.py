"""Summarize a RoboCasa365 benchmark eval written by eval_shard.py.

    python tasks/vla/summarize.py --model_path /path/to/checkpoint-120000 [--split pretrain]

Reads <model_path>/evals/<split>/<task>/stats.json and prints the success rate (%) of every task,
the mean of each task group (atomic_seen 18, composite_seen 16, composite_unseen 16) and the overall
mean over all 50 tasks. Missing tasks are listed and excluded from the means.
"""
import argparse
import json
import os

from robocasa.utils.dataset_registry import TARGET_TASKS

GROUPS = ("atomic_seen", "composite_seen", "composite_unseen")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--split", default="pretrain", choices=["pretrain", "target"])
    parser.add_argument("--per_task", action="store_true", help="also print every task")
    args = parser.parse_args()

    eval_dir = os.path.join(args.model_path, "evals", args.split)
    group_means, all_rates, missing = {}, [], []
    for group in GROUPS:
        rates = []
        for task in TARGET_TASKS[group]:
            path = os.path.join(eval_dir, task, "stats.json")
            if not os.path.exists(path):
                missing.append(task)
                continue
            with open(path) as f:
                rate = 100.0 * json.load(f)["success_rate"]
            rates.append(rate)
            if args.per_task:
                print(f"  {group:17s} {task:40s} {rate:5.1f}")
        group_means[group] = (sum(rates) / len(rates) if rates else float("nan"), len(rates))
        all_rates += rates

    print(f"\n{eval_dir}")
    for group, (mean, n) in group_means.items():
        print(f"{group:17s} {mean:5.1f}  ({n}/{len(TARGET_TASKS[group])} tasks)")
    n_total = sum(len(TARGET_TASKS[g]) for g in GROUPS)
    overall = sum(all_rates) / len(all_rates) if all_rates else float("nan")
    print(f"{'overall':17s} {overall:5.1f}  ({len(all_rates)}/{n_total} tasks)")
    if missing:
        print(f"missing ({len(missing)}): {' '.join(missing)}")


if __name__ == "__main__":
    main()
