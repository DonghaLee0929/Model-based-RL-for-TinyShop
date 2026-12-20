"""TinyShop world model and policy on top of third_party/r2dreamer.

Reused unchanged from r2dreamer: RSSM, encoder/decoder, heads, distributions,
LaProp + AGC, and the Dreamer class (DreamerV3 losses with rep_loss=dreamer).

Added here (class ShopDreamer):
  * elapsed-time head : predicts minutes until the next decision (symexp twohot)
  * action mask       : a head predicts the mask, the policy gives masked
                        actions probability 0 (real mask on real data,
                        predicted mask inside imagination)
  * replay context    : a training window starts from the latent state stored for the
                        step before it (DreamerV3 replay_context)
  * expert agreement  : share of real states where the policy's most likely action is
                        the expert rule's. A metric only; no loss uses the expert.

Added for r7 (2026-12-19; configs shop.events, shop.actor; r6_main is the pure DreamerV3 run):
  * machine events    : one bit per machine, set when its "in repair" flag changed since the
                        previous decision (a breakdown or a repair end), read from consecutive
                        real observations. The bits enter the RSSM next to the action; an event
                        head predicts them from the state and the action, and imagination samples
                        them from it before each step. The factorized prior alone never imagined
                        a breakdown (direction_notes.md).
  * shared scorer     : the policy scores each dispatching action with one network shared by all
                        actions, from a summary of the latent state and that action's row of the
                        decoded state (its slot's queue, its machine). The never-allowed 17th
                        entry (tinyshop/env.py, NO_ACTION) has its own output. The policy still
                        sees only the latent state.
Nothing here applies a shop rule: events and states in imagination come from learned networks,
and the rows are fixed positions of the observation (tinyshop/env.py).

Training follows DreamerV3: every update trains the world model, the policy (REINFORCE
on normalized returns with an entropy bonus) and the value together (phase "joint").
Phase "wm" trains the world model alone; only the model checks use it
(scripts/check_gantt.py, scripts/check_model.py).
"""
import copy
import os
import sys
from collections import OrderedDict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R2_DIR = os.path.join(ROOT, "third_party", "r2dreamer")
if R2_DIR not in sys.path:
    sys.path.insert(0, R2_DIR)


def _private_compile_dir():
    """torch.compile writes its generated code and kernels to a directory and by default keeps
    them as a cache (/tmp/torchinductor_<user>; GBs over a few model sizes, and /tmp is RAM
    under WSL 2 on the training PC). A configuration is rarely compiled twice here, so each
    process gets its own directory on disk, removed when the process ends; directories left
    by processes that were killed are removed at the next start. The cross-run caches are off.
    Child processes (collector, compile workers) inherit the directory and leave it alone."""
    import atexit
    import shutil
    if "TORCHINDUCTOR_CACHE_DIR" in os.environ:
        return
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "0")
    os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "0")
    parent = os.path.join(os.path.expanduser("~"), ".cache", "ie532_compile")
    os.makedirs(parent, exist_ok=True)
    for name in os.listdir(parent):
        try:
            os.kill(int(name), 0)  # the owner is still running
        except ProcessLookupError:
            shutil.rmtree(os.path.join(parent, name), ignore_errors=True)
        except (ValueError, PermissionError):
            pass
    path = os.path.join(parent, str(os.getpid()))
    os.makedirs(path, exist_ok=True)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = path
    owner = os.getpid()
    atexit.register(lambda: os.getpid() == owner and shutil.rmtree(path, ignore_errors=True))


_private_compile_dir()

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from tensordict import TensorDict
from torch.amp import autocast
from torch.optim.lr_scheduler import LambdaLR

import networks
import rssm as r2_rssm
import tools
from dreamer import Dreamer, COMPUTE_DTYPE, MAX_CONSECUTIVE_NONFINITE
from optim import LaProp
from tools import to_f32

from tinyshop.env import (N_ACTION, N_DISPATCH, STATE_DIM, N_SLOT, N_MACHINE, N_STATION,
                          DOWN_INDEX, ACTION_ROWS, STATION_INDEX)

WM_KEYS = ("dyn", "rep", "state", "rew", "con", "dt", "mask")
PHASE_KEYS = {
    "joint": WM_KEYS + ("policy", "value", "repval"),  # DreamerV3 training
    "wm": WM_KEYS,                                     # model checks only
}
EVENT_KEYS = ("event",)  # world-model loss added with shop.events
ROW_SIZE = ACTION_ROWS.shape[-1] + N_SLOT + N_MACHINE  # scorer input per action: features + ids


def load_config(path=None, overrides=()):
    """Merge configs/default.yaml (+ file, + dotlist) with the r2dreamer model config."""
    cfg = OmegaConf.load(os.path.join(ROOT, "configs", "default.yaml"))
    if path:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(path))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    mdir = os.path.join(R2_DIR, "configs", "model")
    model = OmegaConf.merge(OmegaConf.load(os.path.join(mdir, "_base_.yaml")),
                            OmegaConf.load(os.path.join(mdir, f"{cfg.model_size}.yaml")))
    model.pop("defaults", None)
    root = OmegaConf.create({
        "device": cfg.device,
        "env": {"encoder": {"mlp_keys": ".*", "cnn_keys": "$^"},
                "decoder": {"mlp_keys": "state", "cnn_keys": "$^"}},
        "model": OmegaConf.merge(model, cfg.model),
    })
    OmegaConf.resolve(root)
    cfg.model = root.model
    if path and OmegaConf.select(OmegaConf.load(path), "model.loss_scales") is not None:
        # a run's saved config: runs before r7 had neither the events nor the shared scorer
        saved = OmegaConf.load(path)
        cfg.shop.events = OmegaConf.select(saved, "shop.events", default=False)
        cfg.shop.actor = OmegaConf.select(saved, "shop.actor", default="mlp")
    return cfg


class _Box:
    def __init__(self, *shape):
        self.shape = shape


class _ObsSpace:
    spaces = {"state": _Box(STATE_DIM), "mask": _Box(N_ACTION)}


class _ActSpace:
    n = N_ACTION
    shape = (N_ACTION,)
    discrete = True


class MaskedOneHot:
    """Categorical over the allowed actions with a uniform mix over them."""

    def __init__(self, logits, mask, unimix):
        mask = to_f32(mask) > 0.5
        mask = mask | ~mask.any(-1, keepdim=True)  # nothing allowed -> allow all
        logits = to_f32(logits).masked_fill(~mask, -1e9)
        valid = mask.to(torch.float32)
        probs = torch.softmax(logits, -1) * valid
        probs = probs * (1.0 - unimix) + unimix * valid / valid.sum(-1, keepdim=True)
        self.probs = probs
        self.logp = torch.where(mask, torch.log(probs.clamp_min(1e-8)), torch.zeros_like(probs))

    @property
    def mode(self):
        return F.one_hot(self.probs.argmax(-1), self.probs.shape[-1]).to(torch.float32)

    def rsample(self):
        flat = self.probs.detach().reshape(-1, self.probs.shape[-1])
        idx = torch.multinomial(flat, 1).reshape(self.probs.shape[:-1])
        return F.one_hot(idx, self.probs.shape[-1]).to(torch.float32)

    def log_prob(self, onehot):
        return (to_f32(onehot) * self.logp).sum(-1)

    def entropy(self):
        return -(self.probs * self.logp).sum(-1)


class SharedScorer(torch.nn.Module):
    """Policy head that scores every dispatching action with the same network.

    situation = the DreamerV3 actor MLP on the latent features; score(a) = MLP(situation, row a),
    with the actor's layers, units, norm and activation, the first layer applied to the two parts
    separately and summed (one linear layer on their concatenation). The never-allowed 17th entry
    gets a linear output on the situation; its parameters keep the name `wait`, from when that
    entry was a wait action, so that the trained checkpoints load. Output scale as the DreamerV3
    actor's last layer."""

    def __init__(self, config, feat_size, row_size):
        super().__init__()
        units, act = int(config.units), getattr(torch.nn, config.act)
        self.mlp = networks.MLP(config, feat_size)
        self.ctx_in = torch.nn.Linear(units, units, bias=True)
        self.row_in = torch.nn.Linear(row_size, units, bias=False)
        self.norm_in = torch.nn.RMSNorm(units, eps=1e-04, dtype=torch.float32)
        self.act_in = act()
        rest = OmegaConf.create(OmegaConf.to_container(config))
        rest.layers = int(config.layers) - 1
        rest.name = "actor_score"
        rest.symlog_inputs = False
        self.rest = networks.MLP(rest, units)
        self.score = torch.nn.Linear(units, 1, bias=True)
        self.wait = torch.nn.Linear(self.mlp.out_dim, 1, bias=True)
        self.apply(tools.weight_init_)
        with torch.no_grad():
            for last in (self.score, self.wait):
                last.weight.mul_(float(config.outscale))

    def forward(self, feat, rows):
        # feat (..., F), rows (..., N_DISPATCH, row_size) -> logits (..., N_ACTION)
        ctx = self.mlp(feat)
        x = self.ctx_in(ctx).unsqueeze(-2) + self.row_in(rows.to(ctx.dtype))
        x = self.rest(self.act_in(self.norm_in(x)))
        return torch.cat([self.score(x).squeeze(-1), self.wait(ctx)], -1)


class ShopDreamer(Dreamer):
    def __init__(self, cfg):
        config = copy.deepcopy(cfg.model)  # the parent class edits its config in place
        compile_flag = bool(config.compile)
        config.compile = False
        self._shop_ready = False
        super().__init__(config, _ObsSpace(), _ActSpace())
        self.events = bool(cfg.shop.events)
        self.shared_actor = str(cfg.shop.actor) == "shared"
        assert str(cfg.shop.actor) in ("shared", "mlp"), cfg.shop.actor
        self.n_event = len(DOWN_INDEX) if self.events else 0
        if self.events:  # the RSSM input is the action followed by the machine events
            self.rssm = r2_rssm.RSSM(config.rssm, self.embed_size, N_ACTION + self.n_event)
        if self.shared_actor:
            self.actor = SharedScorer(config.actor, self.rssm.feat_size, ROW_SIZE)
        # layout constants (not saved: they follow from tinyshop/env.py)
        ids = torch.cat([F.one_hot(torch.arange(N_DISPATCH) // N_MACHINE, N_SLOT),
                         F.one_hot(torch.arange(N_DISPATCH) % N_MACHINE, N_MACHINE)], -1)
        self.register_buffer("_down_index", torch.as_tensor(DOWN_INDEX), persistent=False)
        self.register_buffer("_action_rows", torch.as_tensor(ACTION_ROWS), persistent=False)
        self.register_buffer("_action_ids", ids.to(torch.float32), persistent=False)
        # Discount per decision as in DreamerV3 and r2dreamer: 1 - 1/horizon (horizon 333 in the
        # r2dreamer model config, 0.997), the same in every domain whatever the episode length
        self.discount = 1.0 - 1.0 / float(self.horizon)
        self.unimix = float(config.actor.dist.unimix_ratio)
        # bfloat16 autocast as in r2dreamer, or plain float32 (fewer GPU calls per step)
        self.amp = str(cfg.shop.precision) == "bfloat16"

        dt_cfg = OmegaConf.create(OmegaConf.to_container(config.reward))
        dt_cfg.name = "dt"
        self.dt_head = networks.MLPHead(dt_cfg, self.rssm.feat_size)
        mask_cfg = OmegaConf.create(OmegaConf.to_container(config.cont))
        mask_cfg.name = "mask"
        mask_cfg.shape = [N_ACTION]
        self.mask_head = networks.MLPHead(mask_cfg, self.rssm.feat_size)
        if self.events:  # events of the next interval from the state and the chosen action
            ev_cfg = OmegaConf.create(OmegaConf.to_container(config.cont))
            ev_cfg.name = "event"
            ev_cfg.shape = [self.n_event]
            self.event_head = networks.MLPHead(ev_cfg, self.rssm.feat_size + N_ACTION)
        self._post_host = None  # host copy of the last posterior latents (replay context)

        self._loss_scales.update({"dt": 1.0, "mask": 1.0, "event": 1.0})
        extra = EVENT_KEYS if self.events else ()
        self._phase_keys = {k: v + extra for k, v in PHASE_KEYS.items()}
        modules = {"rssm": self.rssm, "actor": self.actor, "value": self.value,
                   "reward": self.reward, "cont": self.cont, "encoder": self.encoder,
                   "decoder": self.decoder, "dt": self.dt_head, "mask": self.mask_head}
        if self.events:
            modules["event"] = self.event_head
        self._named_params = OrderedDict(
            (f"{name}.{pname}", p) for name, m in modules.items() for pname, p in m.named_parameters())
        self._optimizer = LaProp(self._named_params.values(), lr=config.lr,
                                 betas=(config.beta1, config.beta2), eps=config.eps)
        warmup = int(config.warmup)
        self._scheduler = LambdaLR(
            self._optimizer, lr_lambda=lambda step: min(1.0, (step + 1) / warmup) if warmup else 1.0)
        n_params = sum(p.numel() for p in self._named_params.values())
        print(f"ShopDreamer: {n_params:,} trainable parameters")
        self._shop_ready = True
        self.train()
        self.clone_and_freeze()
        # torch.compile removes the per-call overhead of the step-by-step loops (RSSM over the
        # sequence, imagination). Each training phase compiles once (1-2 minutes) on first use.
        self._compiled = compile_flag and os.name != "nt"
        if compile_flag and not self._compiled:
            print("torch.compile is skipped on Windows")
        if self._compiled:
            # Default mode, not "reduce-overhead": CUDA-graph capture failed here whenever a batch
            # shape was seen for the first time (Triton kernels are built during the capture), and it
            # is only about 10% faster on the policy update.
            self._cal_grad = torch.compile(self._cal_grad)

    # ------------------------------------------------------------ plumbing
    @staticmethod
    def _share(module):
        frozen = copy.deepcopy(module)
        for p_orig, p_new in zip(module.parameters(), frozen.parameters()):
            p_new.data = p_orig.data
            p_new.requires_grad_(False)
        return frozen

    def clone_and_freeze(self):
        super().clone_and_freeze()
        if getattr(self, "_shop_ready", False):
            self._frozen_dt = self._share(self.dt_head)
            self._frozen_mask = self._share(self.mask_head)
            self._frozen_decoder = self._share(self.decoder)
            if self.events:
                self._frozen_event = self._share(self.event_head)

    def get_initial_state(self, B):
        state = super().get_initial_state(B)
        if self.events:  # "in repair" flags of the last observation
            state["prev_down"] = torch.zeros(B, self.n_event, dtype=torch.float32, device=self.device)
        return state

    def policy(self, actor, feat, mask, rows=None):
        """Action distribution on latent features. With the shared scorer, rows are the
        actions' rows of the decoded state (action_rows(feat) when not given)."""
        if self.shared_actor:
            logits = actor(feat, self.action_rows(feat) if rows is None else rows)
        else:
            logits = actor.last(actor.mlp(feat))
        return MaskedOneHot(logits, mask, self.unimix)

    @torch.no_grad()
    def action_rows(self, feat):
        """(..., N_DISPATCH, ROW_SIZE): for each dispatching action, its slot's queue features and its
        machine's features at the deciding station, read from the decoded state (symlog units,
        the decoder's prediction; the station is its most likely one), then slot and machine ids.
        Constants for the policy: no gradient reaches the decoder."""
        x = self._frozen_decoder._mlp(feat)  # symlog state prediction (the decoder's only MLP key)
        station = x[..., STATION_INDEX:STATION_INDEX + N_STATION].argmax(-1)
        idx = self._action_rows[station]  # (..., N_DISPATCH, features)
        full = x.unsqueeze(-2).expand(*idx.shape[:-1], x.shape[-1])
        rows = torch.gather(full, -1, idx)
        ids = self._action_ids.to(rows.dtype).expand(*rows.shape[:-1], self._action_ids.shape[-1])
        return torch.cat([rows, ids], -1)

    def observed_events(self, data):
        """(B, T, machines) events read from the real states: 1 where a machine's "in repair"
        flag differs from the previous decision's (ctx_down for a window's first step if the
        batch continues an episode); 0 at episode starts."""
        down = to_f32(data["state"][..., self._down_index])
        first = to_f32(data["ctx_down"]) if "ctx_down" in data else down[:, 0]
        prev = torch.cat([first[:, None], down[:, :-1]], 1)
        return (down - prev).abs() * (~data["is_first"]).unsqueeze(-1).to(down.dtype)

    def rssm_input(self, action, event=None):
        """RSSM input: the action, and with shop.events the machine events after it."""
        if not self.events:
            return action
        return torch.cat([action, event.to(action.dtype)], -1)

    @torch.no_grad()
    def imag_step(self, stoch, deter, action, feat=None):
        """One imagined decision: with shop.events the machine events of the interval are first
        drawn from the event head (state and action), then the RSSM steps on both.
        Returns stoch, deter, events (None without events)."""
        event = None
        if self.events:
            feat = self._frozen_rssm.get_feat(stoch, deter) if feat is None else feat
            event = self._frozen_event(torch.cat([feat, action.to(feat.dtype)], -1)).sample()
        stoch, deter = self._frozen_rssm.img_step(stoch, deter, self.rssm_input(action, event))
        return stoch, deter, event

    def preprocess(self, data):
        return data

    def predicted_mask(self, feat, frozen=True):
        head = self._frozen_mask if frozen else self.mask_head
        return (to_f32(head(feat).mean) > 0.5).to(torch.float32)

    # -------------------------------------------------------------- acting
    @torch.no_grad()
    def act(self, obs, state, eval=False):
        """Collection samples the action (DreamerV3); evaluation (eval=True) takes the most
        probable allowed action, as r2dreamer's Dreamer.act(eval=True) does."""
        with autocast(device_type=self.device.type, dtype=COMPUTE_DTYPE, enabled=self.amp):
            return self._act(obs, state, eval)

    @torch.no_grad()
    def _act(self, obs, state, eval=False):
        embed = self._frozen_encoder(obs)
        prev, new = state["prev_action"], {}
        if self.events:
            down = to_f32(obs["state"][..., self._down_index])
            prev = self.rssm_input(prev, (down - state["prev_down"]).abs())  # zeroed at a reset
            new["prev_down"] = down
        stoch, deter, _ = self._frozen_rssm.obs_step(
            state["stoch"], state["deter"], prev, embed, obs["is_first"])
        feat = self._frozen_rssm.get_feat(stoch, deter)
        dist = self.policy(self._frozen_actor, feat, obs["mask"])
        action = dist.mode if eval else dist.rsample()
        return action, TensorDict({"stoch": stoch, "deter": deter, "prev_action": action, **new},
                                  batch_size=state.batch_size)

    # ------------------------------------------------------------ training
    def update(self, batch, phase="joint", during=None):
        """One optimisation step on a batch dict of (B, T, ...) tensors.

        With `during`, the posterior latents of this step are copied to the host and
        during(previous) is called while the GPU computes the step, with the copy made by
        the previous call (None at first). The caller stores them in the replay buffer."""
        self._update_slow_target()
        batch = self._with_context(batch)
        with autocast(device_type=self.device.type, dtype=COMPUTE_DTYPE, enabled=self.amp):
            mets, post_stoch, post_deter = self._cal_grad(batch, phase)
        if during is not None:
            during(self._post_host)
            self._post_host = self._copy_posterior(post_stoch, post_deter)
        grads = [p.grad for p in self._named_params.values() if p.grad is not None]
        n_bad = int((~torch.isfinite(torch.stack(torch._foreach_norm(grads)))).sum()) if grads else 0
        if n_bad:
            self._nf_streak += 1
            self._nf_skipped += 1
            if self._nf_streak > MAX_CONSECUTIVE_NONFINITE:
                raise RuntimeError("too many consecutive non-finite gradient steps")
        else:
            self._nf_streak = 0
            self._agc(self._named_params.values())
            self._optimizer.step()
            self._scheduler.step()
        self._optimizer.zero_grad(set_to_none=True)
        mets["opt/updates_skipped"] = float(self._nf_skipped)
        return {k: float(v.detach()) if torch.is_tensor(v) else float(v) for k, v in mets.items()}

    def _with_context(self, batch):
        """Batches without stored latents start every window from a reset (same graph)."""
        if "ctx_ok" in batch:
            return batch
        B = batch["is_first"].shape[0]
        dev = batch["is_first"].device
        return {**batch, "ctx_ok": torch.zeros(B, dtype=torch.bool, device=dev),
                "ctx_deter": torch.zeros(B, self.rssm._deter, dtype=torch.float16, device=dev),
                "ctx_stoch": torch.zeros(B, self.rssm._stoch, dtype=torch.uint8, device=dev),
                "ctx_down": torch.zeros(B, len(DOWN_INDEX), dtype=torch.float32, device=dev)}

    def _copy_posterior(self, stoch, deter):
        """(category indices uint8, deter float16) on the host; on CUDA an asynchronous copy
        into pinned memory that is complete after the step's synchronisation."""
        idx = stoch.argmax(-1).to(torch.uint8)
        deter = deter.to(torch.float16)
        if self.device.type != "cuda":
            return idx.clone(), deter.clone()
        host = self._post_host
        if host is None or host[0].shape != idx.shape or host[1].shape != deter.shape:
            host = (torch.empty(idx.shape, dtype=torch.uint8, pin_memory=True),
                    torch.empty(deter.shape, dtype=torch.float16, pin_memory=True))
        host[0].copy_(idx, non_blocking=True)
        host[1].copy_(deter, non_blocking=True)
        return host

    def _cal_grad(self, data, phase):
        losses, metrics = {}, {}
        B, T = data["is_first"].shape
        stoch0, deter0 = self.rssm.initial(B)
        ok = data["ctx_ok"]
        ctx_stoch = F.one_hot(data["ctx_stoch"].long(), stoch0.shape[-1]).to(stoch0.dtype)
        initial = (torch.where(ok[:, None, None], ctx_stoch, stoch0),
                   torch.where(ok[:, None], data["ctx_deter"].to(deter0.dtype), deter0))

        # === world model ===
        embed = self.encoder(data)
        event = self.observed_events(data) if self.events else None
        post_stoch, post_deter, post_logit = self.rssm.observe(
            embed, self.rssm_input(data["action"], event), initial, data["is_first"])
        _, prior_logit = self.rssm.prior(post_deter)
        dyn_loss, rep_loss = self.rssm.kl_loss(post_logit, prior_logit, self.kl_free)
        losses["dyn"] = torch.mean(dyn_loss)
        losses["rep"] = torch.mean(rep_loss)
        feat = self.rssm.get_feat(post_stoch, post_deter)
        for key, dist in self.decoder(post_stoch, post_deter).items():
            losses[key] = torch.mean(-dist.log_prob(data[key]))
        losses["rew"] = torch.mean(-self.reward(feat).log_prob(data["reward"]))
        losses["dt"] = torch.mean(-self.dt_head(feat).log_prob(data["dt"]))
        losses["mask"] = torch.mean(-self.mask_head(feat).log_prob(data["mask"]))
        losses["con"] = torch.mean(-self.cont(feat).log_prob(1.0 - to_f32(data["is_terminal"]).unsqueeze(-1)))
        if self.events:  # events of step t+1 from the state at t and the action taken there
            ev = self.event_head(torch.cat([feat[:, :-1], data["action"][:, 1:].to(feat.dtype)], -1))
            losses["event"] = torch.mean(-ev.log_prob(event[:, 1:]))
            with torch.no_grad():
                metrics["event_rate"] = torch.mean(event[:, 1:]) * self.n_event
                metrics["event_pred"] = torch.mean(ev.mean) * self.n_event
        with torch.no_grad():
            metrics["ctx_share"] = torch.mean(ok.float())  # windows that continue a stored latent
            metrics["dyn_entropy"] = torch.mean(self.rssm.get_dist(prior_logit).entropy())
            metrics["dt_mae"] = torch.mean(torch.abs(self.dt_head(feat).mode() - data["dt"]))
            metrics["rew_mae"] = torch.mean(torch.abs(self.reward(feat).mode() - data["reward"]))
            metrics["mask_acc"] = torch.mean((self.predicted_mask(feat, False) == data["mask"]).float())
            # agreement with the expert rule on real states (a metric only)
            not_last = 1.0 - to_f32(data["is_last"])
            pi_real = self.policy(self.actor, feat, data["mask"])
            agree = (pi_real.probs.argmax(-1) == data["expert"]).float()
            metrics["expert_agree"] = torch.sum(agree * not_last) / not_last.sum().clamp(min=1.0)

        if phase == "joint":
            self._actor_critic(data, post_stoch, post_deter, feat, losses, metrics)

        total = sum(losses[k] * self._loss_scales[k] for k in self._phase_keys[phase])
        total.backward()
        metrics.update({f"loss/{k}": v for k, v in losses.items()})
        metrics["opt/loss"] = total
        return metrics, post_stoch.detach(), post_deter.detach()

    def _actor_critic(self, data, post_stoch, post_deter, feat, losses, metrics):
        B, T = data["is_first"].shape
        # === imagination from every real state ===
        start = (post_stoch.reshape(-1, *post_stoch.shape[2:]).detach(),
                 post_deter.reshape(-1, *post_deter.shape[2:]).detach())
        imag_feat, imag_action, imag_mask, imag_rows, imag_event = self._imagine(
            start, data["mask"].reshape(B * T, -1), self.imag_horizon + 1)
        imag_reward = self._frozen_reward(imag_feat).mode()
        imag_dt = self._frozen_dt(imag_feat).mode().clamp(min=0.0)
        imag_cont = self._frozen_cont(imag_feat).mean
        imag_value = self._frozen_value(imag_feat).mode()
        imag_slow_value = self._frozen_slow_value(imag_feat).mode()
        disc = torch.full_like(imag_cont, self.discount)
        step_disc = torch.cat([torch.ones_like(disc[:, :1]), (imag_cont * disc)[:, 1:]], 1)
        weight = torch.cumprod(step_disc, dim=1).detach()
        last = torch.zeros_like(imag_cont)
        ret = self._lambda_return_t(last, 1 - imag_cont, imag_reward, imag_value, imag_value, disc, self.lamb)
        ret_offset, ret_scale = self.return_ema(ret)
        adv = ((ret - imag_value[:, :-1]) / ret_scale).detach()

        policy = self.policy(self.actor, imag_feat, imag_mask, imag_rows)
        logpi = policy.log_prob(imag_action)[:, :-1].unsqueeze(-1)
        entropy = policy.entropy()[:, :-1].unsqueeze(-1)
        w = weight[:, :-1]
        # DreamerV3: REINFORCE on the normalized advantage plus an entropy bonus, weighted by
        # the discounted probability of reaching each imagined state
        losses["policy"] = torch.mean(w * -(logpi * adv + self.act_entropy * entropy))

        value_dist = self.value(imag_feat)
        tar_padded = torch.cat([ret, 0 * ret[:, -1:]], 1)
        losses["value"] = torch.mean(
            w * (-value_dist.log_prob(tar_padded.detach())
                 - value_dist.log_prob(imag_slow_value.detach()))[:, :-1].unsqueeze(-1))

        metrics["ret"] = torch.mean((ret - ret_offset) / ret_scale)
        metrics["imag_return"] = torch.mean(ret[:, 0])
        metrics["imag_dt"] = torch.mean(imag_dt)
        metrics["imag_reward"] = torch.mean(imag_reward)
        metrics["adv_std"] = torch.std(adv)
        metrics["val"] = torch.mean(imag_value)
        metrics["weight"] = torch.mean(weight)
        metrics["action_entropy"] = torch.mean(entropy)
        if imag_event is not None:  # imagined events per decision (all machines), cf. event_rate
            metrics["imag_event_rate"] = torch.mean(imag_event) * self.n_event

        # === value learning on real sequences (gradient reaches the world model) ===
        last, term = to_f32(data["is_last"]).unsqueeze(-1), to_f32(data["is_terminal"]).unsqueeze(-1)
        boot = ret[:, 0].reshape(B, T, 1)
        value = self._frozen_value(feat).mode()
        slow_value = self._frozen_slow_value(feat).mode()
        disc_real = torch.full_like(last, self.discount)
        ret_real = self._lambda_return_t(last, term, data["reward"], value, boot, disc_real, self.lamb)
        ret_padded = torch.cat([ret_real, 0 * ret_real[:, -1:]], 1)
        real_dist = self.value(feat)
        losses["repval"] = torch.mean(
            (1.0 - last)[:, :-1]
            * (-real_dist.log_prob(ret_padded.detach())
               - real_dist.log_prob(slow_value.detach()))[:, :-1].unsqueeze(-1))

    @torch.no_grad()
    def _imagine(self, start, mask0, horizon):
        """Latent rollout of the policy; the mask is predicted after the first step. Returns
        features, actions, masks, the scorer's rows (None without it) and the sampled machine
        events of every step (None without them; the last step's are unused)."""
        feats, actions, masks, rows_all, events = [], [], [], [], []
        stoch, deter = start
        mask = to_f32(mask0)
        for i in range(horizon):
            feat = self._frozen_rssm.get_feat(stoch, deter)
            if i > 0:
                mask = self.predicted_mask(feat)
            rows = self.action_rows(feat) if self.shared_actor else None
            action = self.policy(self._frozen_actor, feat, mask, rows).rsample()
            feats.append(feat)
            actions.append(action)
            masks.append(mask)
            rows_all.append(rows)
            stoch, deter, event = self.imag_step(stoch, deter, action, feat)
            events.append(event)
        stack = lambda xs: None if xs[0] is None else torch.stack(xs, 1)
        return (torch.stack(feats, 1), torch.stack(actions, 1), torch.stack(masks, 1),
                stack(rows_all), stack(events))

    @torch.no_grad()
    def _lambda_return_t(self, last, term, reward, value, boot, disc, lamb):
        """Lambda return with a per-step discount (disc[:, t] covers the step into t)."""
        live = (1 - to_f32(term))[:, 1:] * disc[:, 1:]
        cont = (1 - to_f32(last))[:, 1:] * lamb
        interm = reward[:, 1:] + (1 - cont) * live * boot[:, 1:]
        out = [boot[:, -1]]
        for i in reversed(range(live.shape[1])):
            out.append(interm[:, i] + live[:, i] * cont[:, i] * out[-1])
        return torch.stack(list(reversed(out))[:-1], 1)

    # ------------------------------------------------------- model checks
    @torch.no_grad()
    def open_loop(self, data, context=16):
        """Observe `context` steps, then predict the rest from actions only (with shop.events
        also the machine events read from the real states).

        Returns predictions for steps context..T-1: dt, reward, state, mask.
        """
        with autocast(device_type=self.device.type, dtype=COMPUTE_DTYPE, enabled=self.amp):
            B = data["is_first"].shape[0]
            embed = self.encoder(data)
            act_in = self.rssm_input(data["action"], self.observed_events(data) if self.events else None)
            post_stoch, post_deter, _ = self.rssm.observe(
                embed[:, :context], act_in[:, :context], self.rssm.initial(B),
                data["is_first"][:, :context])
            stoch, deter = self.rssm.imagine_with_action(
                post_stoch[:, -1], post_deter[:, -1], act_in[:, context:])
            feat = self.rssm.get_feat(stoch, deter)
            return {
                "dt": to_f32(self.dt_head(feat).mode()),
                "reward": to_f32(self.reward(feat).mode()),
                "state": to_f32(self.decoder(stoch, deter)["state"].mode()),
                "mask": self.predicted_mask(feat, False),
            }

    @torch.no_grad()
    def imagination_speed(self, batch=4096, steps=64):
        """Decisions per second of the policy running inside the world model."""
        import time
        stoch, deter = self.rssm.initial(batch)
        mask = torch.ones(batch, N_ACTION, device=self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        with autocast(device_type=self.device.type, dtype=COMPUTE_DTYPE, enabled=self.amp):
            for _ in range(steps):
                feat = self._frozen_rssm.get_feat(stoch, deter)
                action = self.policy(self._frozen_actor, feat, mask).rsample()
                self._frozen_dt(feat).mode()
                self._frozen_reward(feat).mode()
                mask = self.predicted_mask(feat)
                stoch, deter, _ = self.imag_step(stoch, deter, action, feat)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return batch * steps / (time.time() - t0)

    # --------------------------------------------------------- checkpoint
    def checkpoint(self):
        return {"agent": self.state_dict(), "optimizer": self._optimizer.state_dict(),
                "scheduler": self._scheduler.state_dict()}

    def restore(self, ckpt):
        missing, unexpected = self.load_state_dict(ckpt["agent"], strict=False)
        # frozen copies share the trained weights and are rebuilt below; checkpoints before r7 lack
        # the decoder's
        missing = [k for k in missing if not k.startswith("_frozen_decoder.")]
        if missing or unexpected:
            old = any(k.startswith("_prior_actor.") for k in unexpected)
            raise RuntimeError(
                "checkpoint does not match the model"
                + (" (written by the earlier training with imitation and a PMPO prior)" if old else "")
                + f": missing {missing[:3]}, unexpected {unexpected[:3]}")
        if "optimizer" in ckpt:  # snapshots/update_*.pt (agent/runner.py save) keep the weights only
            self._optimizer.load_state_dict(ckpt["optimizer"])
            self._scheduler.load_state_dict(ckpt["scheduler"])
        self.clone_and_freeze()
