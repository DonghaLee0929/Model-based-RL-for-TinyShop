"""Load a trained ShopDreamer from a run directory, optionally onto another device.

A run's config.yaml stores the model section already resolved, so `device: cuda:0`
appears at every network, not only at the top. A top-level `device=cpu` override
does not reach them, and building the model on a machine where CUDA is busy or
hidden fails. `load_agent` sets every `device` key in the config instead.

On CPU the model runs in float32 (no autocast) and torch uses the threads that
OMP_NUM_THREADS allows, so a figure can be drawn next to a training run without
touching its GPU:
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 nice -n 19 python -m viz.gantt --logdir ... --device cpu
"""
import os

import torch
from omegaconf import DictConfig, ListConfig


def set_device(node, device):
    """Set every key named `device` under an OmegaConf node, in place."""
    if isinstance(node, DictConfig):
        for key in list(node.keys()):
            if key == "device":
                node[key] = device
            else:
                set_device(node._get_node(key), device)
    elif isinstance(node, ListConfig):
        for item in node:
            set_device(item, device)


def load_agent(logdir, ckpt="latest.pt", device=None):
    """Return (cfg, agent, checkpoint dict) of `<logdir>/<ckpt>`; `device` None keeps the run's.
    ckpt may be latest.pt, best.pt or snapshots/update_<updates>.pt."""
    from agent.model import ShopDreamer, load_config
    cfg = load_config(os.path.join(logdir, "config.yaml"))
    if device:
        set_device(cfg, str(device))
    agent = ShopDreamer(cfg).to(cfg.device)
    if torch.device(cfg.device).type == "cpu":
        agent.amp = False
    state = torch.load(os.path.join(logdir, ckpt), map_location=cfg.device, weights_only=False)
    agent.restore(state["model"])     # snapshots have no optimizer state; restore skips it
    return cfg, agent, state
