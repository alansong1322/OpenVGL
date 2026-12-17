import torch


def build_optimizer(model, config):
    backbone_ids = {id(p) for p in model.backbone.parameters()}
    head_named = [
        (n, p) for n, p in model.named_parameters() if id(p) not in backbone_ids
    ]
    groups = []
    for parameters, lr in (
        (list(model.backbone.named_parameters()), config["backbone_lr"]),
        (head_named, config["head_lr"]),
    ):
        no_decay, decay = [], []
        for name, parameter in parameters:
            if parameter.requires_grad:
                target = (
                    no_decay if parameter.ndim <= 1 or name.endswith(".bias") else decay
                )
                target.append(parameter)
        for parameters, weight_decay in (
            (no_decay, 0.0),
            (decay, config["weight_decay"]),
        ):
            if parameters:
                groups.append(dict(params=parameters, lr=lr, weight_decay=weight_decay))
    return torch.optim.AdamW(
        groups, lr=config["head_lr"], betas=tuple(config["betas"]), eps=config["eps"]
    )


def build_scheduler(optimizer, steps):
    return torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[g["lr"] for g in optimizer.param_groups],
        total_steps=steps,
        pct_start=0.1,
        anneal_strategy="cos",
        div_factor=1000,
        final_div_factor=100,
        cycle_momentum=True,
        base_momentum=0.85,
        max_momentum=0.95,
    )


def restore_head_optimizer(optimizer, checkpoint):
    previous = torch.load(checkpoint, map_location="cpu", weights_only=True)
    for old, new in zip(
        previous["param_groups"],
        optimizer.param_groups[-len(previous["param_groups"]) :],
    ):
        if len(old["params"]) != len(new["params"]):
            raise ValueError(
                "Head optimizer parameters do not match the head-only checkpoint"
            )
        for key, parameter in zip(old["params"], new["params"]):
            state = previous["state"].get(key)
            if state is not None:
                optimizer.state[parameter] = {
                    k: (
                        v.to(parameter.device)
                        if torch.is_tensor(v) and k != "step"
                        else v
                    )
                    for k, v in state.items()
                }
