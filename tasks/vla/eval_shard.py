"""Run RoboCasa eval for an explicit list of tasks (or task sets).

Same logic as Isaac-GR00T/scripts/run_eval.py::run_client, but the task list can be
given explicitly so evals can be sharded across jobs. Per-task stats.json under
<model_path>/evals/<split>/<task>/ makes it resumable: finished tasks are skipped.

The policy server runs in a background thread of this process; the client steps
`--n_envs` parallel RoboCasa environments and queries it over ZMQ on `--port`.

--num_shards/--shard_id split the task list across parallel jobs. The split is balanced
by task *horizon* (greedy longest-first bin packing), not by task count: the 50-task
benchmark set spans 450 to 4350 steps per episode, so equal-count shards would differ in
wall time by several fold.
"""

import argparse
import json
import os
import traceback
import threading
import time

import numpy as np
from robocasa.utils.dataset_registry import TASK_SET_REGISTRY
from robocasa.utils.dataset_registry_utils import get_task_horizon

from gr00t.eval.robot import RobotInferenceServer
from gr00t.eval.simulation import (
    MultiStepConfig,
    SimulationConfig,
    SimulationInferenceClient,
    VideoConfig,
)
from gr00t.experiment.data_config import DATA_CONFIG_MAP
from gr00t.model.policy import Gr00tPolicy


def run_server(data_config, model_path, embodiment_tag, port, denoising_steps):
    data_config = DATA_CONFIG_MAP[data_config]
    policy = Gr00tPolicy(
        model_path=model_path,
        modality_config=data_config.modality_config(),
        modality_transform=data_config.transform(),
        embodiment_tag=embodiment_tag,
        denoising_steps=denoising_steps,
    )
    RobotInferenceServer(policy, port=port).run()


def run_client(args, env_names):
    client = SimulationInferenceClient(host=args.host, port=args.port)
    print("modality configs:", list(client.get_modality_config().keys()), flush=True)

    for env_name in env_names:
        video_dir = os.path.join(args.video_dir or args.model_path, "evals", args.split, env_name)
        stats_path = os.path.join(video_dir, "stats.json")
        if os.path.exists(stats_path):
            print(f"{env_name}: stats exist, skipping", flush=True)
            continue

        horizon = get_task_horizon(env_name)
        config = SimulationConfig(
            env_name=f"robocasa/{env_name}",
            split=args.split,
            n_episodes=args.n_episodes,
            n_envs=args.n_envs,
            video=VideoConfig(video_dir=None if args.no_video else video_dir),
            multistep=MultiStepConfig(
                n_action_steps=args.n_action_steps, max_episode_steps=horizon
            ),
        )

        t0 = time.time()
        print(f"=== {env_name} (horizon={horizon}) ===", flush=True)
        # One retry: a vec-env worker occasionally dies at task startup (surfacing as
        # EOFError on its pipe, with no traceback -- it is killed by a signal, not raising),
        # most often on the first task of a run, while the frozen scene backbone is still
        # being loaded onto the same GPU the workers render on. Rebuilding the envs clears
        # it, and that is far cheaper than leaving the task for a second pass that has to
        # reload the whole policy.
        for attempt in range(2):
            try:
                _, episode_successes = client.run_simulation(config)
                break
            except Exception as e:
                print(
                    f"{env_name}: EXCEPTION {e!r} (attempt {attempt + 1}/2)\n"
                    f"{traceback.format_exc()}",
                    flush=True,
                )
                episode_successes = None
                try:  # which vec-env worker died, and how (negative = killed by that signal)
                    procs = getattr(client.env, "processes", [])
                    print(f"{env_name}: worker exitcodes {[p.exitcode for p in procs]}", flush=True)
                    client.env.close(terminate=True)
                except Exception:
                    pass
                client.env = None
                time.sleep(10)
        if episode_successes is None:
            continue

        success_rate = float(np.mean(episode_successes))
        os.makedirs(video_dir, exist_ok=True)
        with open(stats_path, "w") as f:
            json.dump(
                {"num_episodes": len(episode_successes), "success_rate": success_rate}, f, indent=4
            )
        print(
            f"{env_name}: success_rate={success_rate:.2f} "
            f"over {len(episode_successes)} eps in {(time.time() - t0) / 60:.1f} min",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--tasks", type=str, nargs="+", default=None, help="explicit task names")
    parser.add_argument(
        "--task_set", type=str, nargs="+", default=None, help="task set names from the registry"
    )
    parser.add_argument("--split", type=str, choices=["pretrain", "target"], required=True)
    parser.add_argument("--embodiment_tag", type=str, default="new_embodiment")
    parser.add_argument(
        "--data_config",
        type=str,
        default="auto",
        help="auto: panda_omron_scene if the checkpoint uses scene tokens, else panda_omron",
    )
    parser.add_argument(
        "--scene_checkpoint",
        type=str,
        default=None,
        help="OpenVGL backbone weights; overrides the path stored in the checkpoint config "
        "(same as setting $OPENVGL_CKPT)",
    )
    parser.add_argument("--denoising_steps", type=int, default=4)
    parser.add_argument("--n_episodes", type=int, default=50)
    parser.add_argument("--n_envs", type=int, default=5)
    parser.add_argument("--n_action_steps", type=int, default=16)
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--video_dir", type=str, default=None)
    parser.add_argument("--no_video", action="store_true")
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    args = parser.parse_args()

    if args.scene_checkpoint:
        os.environ["OPENVGL_CKPT"] = os.path.abspath(args.scene_checkpoint)
    if args.data_config == "auto":
        with open(os.path.join(args.model_path, "config.json")) as f:
            uses_scene_tokens = bool(json.load(f).get("scene_cfg"))
        args.data_config = "panda_omron_scene" if uses_scene_tokens else "panda_omron"
    print(f"data config: {args.data_config}", flush=True)

    env_names = list(args.tasks or [])
    for ts in args.task_set or []:
        env_names += TASK_SET_REGISTRY[ts]
    # dedupe, keep order
    env_names = list(dict.fromkeys(env_names))
    assert env_names, "no tasks given (use --tasks and/or --task_set)"

    if args.num_shards > 1:
        shards = [[] for _ in range(args.num_shards)]
        loads = [0] * args.num_shards
        for name in sorted(env_names, key=get_task_horizon, reverse=True):
            i = min(range(args.num_shards), key=lambda j: loads[j])
            shards[i].append(name)
            loads[i] += get_task_horizon(name)
        print(f"shard {args.shard_id}/{args.num_shards}: horizon load {loads}", flush=True)
        env_names = shards[args.shard_id]

    print(f"evaluating {len(env_names)} tasks: {env_names}", flush=True)

    threading.Thread(
        target=run_server,
        args=(args.data_config, args.model_path, args.embodiment_tag, args.port, args.denoising_steps),
        daemon=True,
    ).start()
    time.sleep(1)
    run_client(args, env_names)
