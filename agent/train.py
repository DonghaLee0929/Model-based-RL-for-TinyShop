"""Training. Run from the project root:

  python -m agent.train --logdir results/run_a [key=value ...]
  add --resume to continue a stopped run.

DreamerV3 (agent/dreamerv3.py): from the first decision a collector process steps the
simulators with the current policy while the GPU trains the world model and the
policy/value together; train_ratio fixes replayed decisions per collected decision.

This file stays light on purpose: the collection processes import it again when
they start, and they must not load torch (see agent/collect.py).
"""
import argparse
import os


def main():
    import signal
    import sys
    # SIGTERM ends the run like an exception: the collector is stopped and the compile
    # directory (agent/model.py) is removed
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    import torch
    from agent.model import load_config
    from agent.runner import Run
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--logdir", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("overrides", nargs="*", help="key=value, e.g. model_size=size25M")
    args = ap.parse_args()
    overrides = list(args.overrides) + ([f"logdir={args.logdir}"] if args.logdir else [])
    saved = os.path.join(args.logdir or "", "config.yaml")
    if args.resume and args.logdir and os.path.exists(saved):
        cfg = load_config(saved)
    else:
        cfg = load_config(args.config, overrides)
    torch.set_float32_matmul_precision("high")
    run = Run(cfg, args.resume)
    run.train()


if __name__ == "__main__":
    main()
