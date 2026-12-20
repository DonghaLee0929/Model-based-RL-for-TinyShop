"""Check 3a: the training update ("joint") and the world-model-only update used by the
model checks ("wm") run on a small model with a little rule data."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from agent.model import ShopDreamer, load_config
from agent.collect import EpisodeBuffer, collect_rule_episodes
from agent.evaluate import evaluate_policy, world_model_accuracy

if __name__ == "__main__":
    cfg = load_config(None, ["model.deter=512", "model.hidden=128", "model.units=128", "batch_size=8", "batch_length=32", "model.compile=false"] + sys.argv[1:])
    agent = ShopDreamer(cfg).to(cfg.device)
    buf = EpisodeBuffer(1e6)
    kw = {"episode_days": 1}
    for ep in collect_rule_episodes([("atcs_noisy", 1000), ("random", 1001)], kw, "atcs_best", 1):
        buf.add(ep)
    print("buffer decisions", buf.steps)
    for phase in ("wm", "joint"):
        agent.update(buf.sample(8, 32, agent.device), phase)
        t0 = time.time()
        for _ in range(20):
            m = agent.update(buf.sample(8, 32, agent.device), phase)
        print(phase, f"{(time.time()-t0)/20*1000:.0f} ms/update", {k: round(v, 3) for k, v in m.items() if k.startswith("loss/") or k in ("dt_mae", "mask_acc", "opt/loss", "imag_return", "imag_dt")})
    agent.eval()
    s, ep = evaluate_policy(agent, 2, 42)
    print("eval 2 days:", {k: round(v, 3) for k, v in s.items()})
    print("wm acc h1:", world_model_accuracy(agent, ep, n=64)["h1"])
    print("imagination speed", round(agent.imagination_speed(1024, 16)), "decisions/s")
    ck = agent.checkpoint(); agent2 = ShopDreamer(cfg).to(cfg.device); agent2.restore(ck); print("restore ok")
