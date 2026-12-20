"""Dreams that start from the agent's own belief state.

While acting, the agent carries its latent from the start of the episode, and training
starts almost every window from the stored posterior of the previous decision
(`ctx_share` in metrics.jsonl). A window that restarts the latent from a reset in the
middle of an episode is a state the model rarely trained on: on r3_nodisc (2026-12-18)
16 decisions after a reset the posterior recovered 89% of the machine states and the
one-step prediction 76%, after 64 decisions 99% and 96%.

So the figures filter the posterior once over the whole trajectory, from its first
decision, and start each dream from the posterior at the cut. The `context` decisions
shown before the cut are only what the figure draws; the model has seen everything
before them, as the agent had.
"""
import numpy as np
import torch
from torch.amp import autocast

from tinyshop.env import N_ACTION


def episode_batch(episode, device):
    """Model input for a whole trajectory (batch 1): the previous action one-hot (none at
    the first decision) and is_first only at the first decision, as the agent acted."""
    T = len(episode["action"])
    prev = np.zeros((1, T, N_ACTION), np.float32)
    prev[0, np.arange(1, T), episode["action"][:-1]] = 1.0
    is_first = np.zeros((1, T), bool)
    is_first[0, 0] = True
    t = lambda x, dtype=torch.float32: torch.as_tensor(x, dtype=dtype, device=device)
    return {"state": t(episode["state"][None]), "mask": t(episode["mask"][None]),
            "action": t(prev), "is_first": t(is_first, torch.bool)}


def observed_input(agent, data):
    """RSSM input of real decisions: the previous action and, in runs with shop.events (r7 on),
    the machine events read from the real states (agent.observed_events), as the agent saw them."""
    return agent.rssm_input(data["action"], agent.observed_events(data) if agent.events else None)


@torch.no_grad()
def history_posterior(agent, episode):
    """Posterior (stoch, deter) after each decision, filtered from the first one. (T, ...)"""
    from dreamer import COMPUTE_DTYPE
    with autocast(device_type=agent.device.type, dtype=COMPUTE_DTYPE, enabled=agent.amp):
        data = episode_batch(episode, agent.device)
        embed = agent.encoder(data)
        stoch, deter, _ = agent.rssm.observe(embed, observed_input(agent, data), agent.rssm.initial(1),
                                             data["is_first"])
    return stoch[0], deter[0]


def start_latent(post, cuts):
    """Posterior at the given decisions (the last observed one of each window). (B, ...)"""
    idx = torch.as_tensor(np.asarray(cuts), dtype=torch.long, device=post[1].device)
    return post[0][idx], post[1][idx]


@torch.no_grad()
def open_loop_from(agent, start, actions):
    """Predict from start latents (B, ...) given the actions (B, H, N_ACTION); actions[:, i]
    leads into predicted decision i (the previous-action input of agent/evaluate.window_batch).
    Each step is agent.imag_step, the step of imagination training: in runs with shop.events
    the machine events of the interval are drawn from the model's event head, never read from
    the real run (that would tell the dream when machines break down); without events it is
    the RSSM prior step alone (as rssm.imagine_with_action, the same draws).
    Same heads as ShopDreamer.open_loop: dt, reward, state, mask."""
    from dreamer import COMPUTE_DTYPE
    from tools import to_f32
    with autocast(device_type=agent.device.type, dtype=COMPUTE_DTYPE, enabled=agent.amp):
        stoch, deter = start
        stochs, deters = [], []
        for i in range(actions.shape[1]):
            stoch, deter, _ = agent.imag_step(stoch, deter, actions[:, i])
            stochs.append(stoch)
            deters.append(deter)
        stoch, deter = torch.stack(stochs, 1), torch.stack(deters, 1)
        feat = agent.rssm.get_feat(stoch, deter)
        return {"dt": to_f32(agent.dt_head(feat).mode()),
                "reward": to_f32(agent.reward(feat).mode()),
                "state": to_f32(agent.decoder(stoch, deter)["state"].mode()),
                "mask": agent.predicted_mask(feat, False)}
