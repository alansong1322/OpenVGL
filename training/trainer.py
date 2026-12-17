import json
import os
import time
from pathlib import Path
import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, set_seed
from datasets.loading import create_loader
from openvgl import OpenVGL
from openvgl.checkpoint import load_weights
from training.io import save_json
from training.objective import GeometryObjective
from training.optimizer import build_optimizer, build_scheduler, restore_head_optimizer


def move_to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {k: move_to_device(v, device) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(move_to_device(v, device) for v in value)
    return value


class GeometryTrainer:
    def __init__(
        self, config, model_config, data_root, output, initialization, resume=None
    ):
        self.config, self.output = config, Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.checkpoints = self.output / "checkpoints"
        self.checkpoints.mkdir(exist_ok=True)
        os.environ["PYTHONHASHSEED"] = str(config["seed"])
        set_seed(config["seed"])
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = False
        self.accelerator = Accelerator(
            gradient_accumulation_steps=config["accumulation"],
            mixed_precision="bf16",
            step_scheduler_with_optimizer=False,
            kwargs_handlers=[
                DistributedDataParallelKwargs(find_unused_parameters=False)
            ],
        )
        set_seed(config["seed"], device_specific=True)
        self.model = OpenVGL(**model_config)
        if not resume:
            load_weights(
                self.model, initialization, backbone_only=config["freeze_backbone"]
            )
        self.model.backbone.requires_grad_(not config["freeze_backbone"])
        self.loader = create_loader(data_root, config, self.accelerator.process_index)
        self.optimizer = build_optimizer(self.model, config["optimizer"])
        self.model = self.accelerator.prepare(self.model)
        self.scheduler = build_scheduler(self.optimizer, config["schedule_steps"])
        self.optimizer, self.scheduler = self.accelerator.prepare(
            self.optimizer, self.scheduler
        )
        self.start = 0
        if resume:
            state = json.loads((Path(resume) / "state.json").read_text())
            if (
                state["stage"] != config["stage"]
                or state["schedule_steps"] != config["schedule_steps"]
            ):
                raise ValueError(
                    "Resume checkpoint belongs to a different training phase or schedule"
                )
            self.accelerator.load_state(str(resume))
            rng_path = (
                Path(resume) / f"augmentation_{self.accelerator.process_index}.json"
            )
            if rng_path.exists():
                self.loader.load_state_dict(json.loads(rng_path.read_text()))
            self.start = state["step"]
        elif config["stage"] == 2:
            restore_head_optimizer(
                self.optimizer.optimizer, Path(initialization).parent / "optimizer.bin"
            )
        elif any(self.checkpoints.glob("step_*")):
            raise ValueError(
                "This output contains checkpoints; use --resume or a new output directory"
            )
        self.loader.batch_sampler.start_step = self.start
        self.objective = GeometryObjective(config["normal_datasets"])
        if self.accelerator.is_main_process:
            save_json(self.output / "config.json", dict(config, model=model_config))
        self.accelerator.wait_for_everyone()

    def save_checkpoint(self, step):
        final = self.checkpoints / f"step_{step:06d}"
        partial = self.checkpoints / f".step_{step:06d}.incomplete"
        if final.exists() or partial.exists():
            raise FileExistsError(f"Checkpoint already exists: {final}")
        self.accelerator.wait_for_everyone()
        self.accelerator.save_state(str(partial), safe_serialization=False)
        save_json(
            partial / f"augmentation_{self.accelerator.process_index}.json",
            self.loader.state_dict(),
        )
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            save_json(
                partial / "state.json",
                dict(
                    stage=self.config["stage"],
                    step=step,
                    global_step=self.config["offset"] + step,
                    schedule_steps=self.config["schedule_steps"],
                ),
            )
            partial.rename(final)
            save_json(
                self.checkpoints / "latest.json", dict(path=final.name, step=step)
            )
            for previous in self.checkpoints.glob("step_*"):
                if previous != final:
                    for name in ("optimizer.bin", "scheduler.bin", "scaler.pt"):
                        (previous / name).unlink(missing_ok=True)
                    for pattern in ("random_states_*.pkl", "augmentation_*.json"):
                        for path in previous.glob(pattern):
                            path.unlink()
            print(f"Saved {final}", flush=True)
        self.accelerator.wait_for_everyone()

    def train(self):
        accelerator, config = self.accelerator, self.config
        self.model.train()
        completed, started = self.start, time.monotonic()
        sums = {}
        self.optimizer.zero_grad(set_to_none=True)
        for batch in self.loader:
            batch = move_to_device(batch, accelerator.device)
            with accelerator.accumulate(self.model):
                with accelerator.autocast():
                    prediction = self.model(
                        torch.stack([v["img"] for v in batch], dim=1)
                    )
                loss, details = self.objective(prediction, batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                accelerator.backward(loss)
                for key, value in dict(loss=loss, **details).items():
                    sums[key] = (
                        sums.get(key, 0.0)
                        + float(value.detach() if torch.is_tensor(value) else value)
                        / config["accumulation"]
                    )
                sync = accelerator.sync_gradients
                if sync:
                    norm = accelerator.clip_grad_norm_(self.model.parameters(), 1.0)
                    bad = accelerator.reduce(
                        (~torch.isfinite(norm)).int(), reduction="sum"
                    )
                    if bad.item():
                        raise FloatingPointError("Nonfinite training gradient")
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
            del prediction, details, loss, batch
            if not sync:
                continue
            completed += 1
            if (
                completed <= self.start + 3
                or completed % 10 == 0
                or completed == config["steps"]
            ):
                values = accelerator.reduce(
                    torch.tensor(list(sums.values()), device=accelerator.device),
                    reduction="mean",
                )
                stats = dict(zip(sums, values.tolist()))
                stats.update(
                    step=completed,
                    global_step=config["offset"] + completed,
                    grad_norm=float(norm),
                    lr=max(g["lr"] for g in self.optimizer.param_groups),
                    seconds_per_update=(time.monotonic() - started)
                    / (completed - self.start),
                )
                if accelerator.is_main_process:
                    save_json(self.output / "progress.json", stats)
                    print(json.dumps(stats), flush=True)
            sums = {}
            if (
                completed % config["checkpoint_every"] == 0
                or completed == config["steps"]
            ):
                self.save_checkpoint(completed)
        if completed != config["steps"]:
            raise RuntimeError(
                f"Training ended at {completed}/{config['steps']} updates"
            )
        accelerator.wait_for_everyone()
        accelerator.end_training()
