"""PPO actor-critic on the same 10 by 10 convolutional grid as the Q-network."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributions import Categorical

from battleship.agents import Mask, Obs
from battleship.game import BOARD_SIZE, N_CELLS, BattleshipEnv
from battleship.play import evaluate
from battleship.seed import set_seed


@dataclass(frozen=True)
class PPOConfig:
    """Hyper-parameters of one PPO run. The CNN width matches the Q-network."""

    seed: int = 42
    episodes: int = 20000
    n_envs: int = 32
    channels: int = 64
    depth: int = 6
    rollout_steps: int = 64
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    lr: float = 3e-4
    update_epochs: int = 4
    minibatch_size: int = 256
    eval_every: int = 1000
    eval_games: int = 100
    grad_clip: float = 0.5


class ActorCritic(nn.Module):
    """Six 3 by 3 convolutions keep the grid. A 1 by 1 head scores cells, a pool scores the state."""

    def __init__(self, channels: int = 64, depth: int = 6) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Conv2d(4, channels, 3, padding=1), nn.ReLU()]
        for _ in range(depth - 1):
            layers.extend([nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU()])
        self.trunk = nn.Sequential(*layers)
        self.policy = nn.Conv2d(channels, 1, 1)
        self.value_head = nn.Linear(channels, 1)

    def forward(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        """``obs`` is ``(B, 4, 10, 10)``. Returns logits ``(B, 100)`` and values ``(B,)``."""
        hidden = self.trunk(obs)
        logits = self.policy(hidden).reshape(obs.shape[0], N_CELLS)
        pooled = hidden.mean(dim=(2, 3))
        value = self.value_head(pooled).squeeze(-1)
        return logits, value


def masked_logits(logits: Tensor, legal: Tensor) -> Tensor:
    """Illegal cells get a large negative logit, so the categorical distribution cannot choose them.

    ``-inf`` is avoided: its gradient through ``log_softmax`` is NaN and poisons the next forward.
    """
    return logits.masked_fill(~legal, -1.0e9)


def policy_entropy(logits: Tensor) -> Tensor:
    """Entropy of a masked categorical. Zero-probability cells do not contribute NaNs."""
    log_probs = torch.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    terms = torch.where(probs > 0, -probs * log_probs, torch.zeros_like(probs))
    return terms.sum(dim=-1)


class PPOAgent:
    """Greedy policy: the legal cell with the largest logit."""

    name = "PPO"

    def __init__(self, net: ActorCritic, device: torch.device) -> None:
        self.net = net.to(device).eval()
        self.device = device

    def select(self, obs: Obs, legal: Mask) -> int:
        with torch.inference_mode():
            logits, _value = self.net(torch.from_numpy(obs).unsqueeze(0).to(self.device))
            legal_t = torch.from_numpy(legal).unsqueeze(0).to(self.device)
            return int(masked_logits(logits, legal_t).argmax(dim=1).item())


def ppo_loss(
    net: ActorCritic,
    obs: Tensor,
    legal: Tensor,
    actions: Tensor,
    old_log_prob: Tensor,
    advantages: Tensor,
    returns: Tensor,
    clip: float,
    entropy_coef: float,
    value_coef: float,
) -> Tensor:
    """Clipped policy loss, value MSE and an entropy bonus."""
    logits, values = net(obs)
    dist = Categorical(logits=masked_logits(logits, legal))
    new_log_prob = dist.log_prob(actions)
    ratio = (new_log_prob - old_log_prob).exp()
    clipped = ratio.clamp(1.0 - clip, 1.0 + clip)
    policy = -torch.minimum(ratio * advantages, clipped * advantages).mean()
    value = F.mse_loss(values, returns)
    entropy = policy_entropy(masked_logits(logits, legal)).mean()
    return policy + value_coef * value - entropy_coef * entropy


def gae(
    rewards: Tensor,
    dones: Tensor,
    values: Tensor,
    next_value: Tensor,
    gamma: float,
    lam: float,
) -> tuple[Tensor, Tensor]:
    """Generalized advantage estimation. ``dones`` cuts the bootstrap at episode boundaries."""
    advantages = torch.zeros_like(rewards)
    last = torch.zeros(rewards.shape[1], device=rewards.device)
    for step in reversed(range(rewards.shape[0])):
        nxt = next_value if step == rewards.shape[0] - 1 else values[step + 1]
        mask = 1.0 - dones[step]
        delta = rewards[step] + gamma * nxt * mask - values[step]
        last = delta + gamma * lam * mask * last
        advantages[step] = last
    return advantages, advantages + values


@dataclass
class PPOResult:
    """Learning curve and the best checkpoint of one PPO run."""

    config: PPOConfig
    episodes: list[int] = field(default_factory=list)
    eval_mean_shots: list[float] = field(default_factory=list)
    train_mean_shots: list[float] = field(default_factory=list)
    best_mean_shots: float = float("inf")
    best_episode: int = 0
    best_state: dict[str, Tensor] = field(default_factory=dict)


def train_ppo(
    config: PPOConfig,
    device: torch.device,
    log: Callable[[str], None] = print,
) -> PPOResult:
    """Collect short rollouts from parallel games and apply clipped PPO updates."""

    # fix every generator before the fleets and the network are created
    set_seed(config.seed)
    log("Алгоритм: PPO")

    # n_envs independent games; each seed differs so the fleets differ
    envs = [BattleshipEnv(config.seed * 1000 + index) for index in range(config.n_envs)]
    obs = np.stack([env.observation() for env in envs])
    legal = np.stack([env.legal_mask() for env in envs])

    # one actor-critic: logits choose the cell, the value estimates the return
    net = ActorCritic(config.channels, config.depth).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=config.lr)

    # greedy evaluation uses a fixed set of fleets, separate from the training seeds
    eval_seeds = list(range(10_000, 10_000 + config.eval_games))
    result = PPOResult(config=config)
    finished = 0
    next_eval = config.eval_every
    recent: list[int] = []

    while finished < config.episodes:

        # sample a short rollout, then freeze its log-probs and advantages
        batch = _rollout(net, envs, obs, legal, config, device, recent)
        obs, legal = batch.obs, batch.legal
        finished += batch.finished

        # several epochs of clipped updates on that same rollout
        _ppo_update(net, optimizer, batch, config)
        if finished >= next_eval or finished >= config.episodes:

            # greedy play
            stats = evaluate(PPOAgent(net, device), eval_seeds)
            net.train()
            train_mean = float(np.mean(recent[-200:])) if recent else float("nan")
            result.episodes.append(finished)
            result.eval_mean_shots.append(stats.mean)
            result.train_mean_shots.append(train_mean)
            log(f"Эпизодов {finished}/{config.episodes}: eval {stats.mean:.2f} выстрелов, train {train_mean:.2f}")

            if stats.mean < result.best_mean_shots:
                result.best_mean_shots = stats.mean
                result.best_episode = finished
                result.best_state = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
            next_eval = (finished // config.eval_every + 1) * config.eval_every

    # saving best checkpoint
    if not result.best_state:
        result.best_state = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
    return result


@dataclass
class _Rollout:
    obs: npt.NDArray[np.float32]
    legal: npt.NDArray[np.bool_]
    flat_obs: Tensor
    flat_legal: Tensor
    actions: Tensor
    old_log_prob: Tensor
    advantages: Tensor
    returns: Tensor
    finished: int


def _rollout(
    net: ActorCritic,
    envs: list[BattleshipEnv],
    obs: npt.NDArray[np.float32],
    legal: npt.NDArray[np.bool_],
    config: PPOConfig,
    device: torch.device,
    recent: list[int],
) -> _Rollout:

    # one row per time step, one column per parallel game
    steps = config.rollout_steps
    count = config.n_envs
    stored_obs = torch.zeros((steps, count, 4, BOARD_SIZE, BOARD_SIZE), device=device)
    stored_legal = torch.zeros((steps, count, N_CELLS), dtype=torch.bool, device=device)
    actions = torch.zeros((steps, count), dtype=torch.long, device=device)
    log_probs = torch.zeros((steps, count), device=device)
    rewards = torch.zeros((steps, count), device=device)
    dones = torch.zeros((steps, count), device=device)
    values = torch.zeros((steps, count), device=device)
    filled = 0
    finished = 0

    # sampling only
    net.eval()
    for step in range(steps):
        obs_t = torch.from_numpy(obs).to(device)
        legal_t = torch.from_numpy(legal).to(device)
        with torch.no_grad():
            logits, value = net(obs_t)
            dist = Categorical(logits=masked_logits(logits, legal_t))
            action = dist.sample()
            log_prob = dist.log_prob(action)

        # keep the state that produced the action
        stored_obs[step] = obs_t
        stored_legal[step] = legal_t
        actions[step] = action
        log_probs[step] = log_prob
        values[step] = value
        next_obs = np.empty_like(obs)
        next_legal = np.empty_like(legal)

        for index, env in enumerate(envs):
            step_obs, reward, done, _info = env.step(int(action[index].item()))
            next_obs[index] = step_obs
            next_legal[index] = env.legal_mask()
            rewards[step, index] = float(reward)
            dones[step, index] = float(done)

            # a finished game is counted, then that slot starts a new fleet
            if done:
                recent.append(env.shots)
                finished += 1
                next_obs[index] = env.reset()
                next_legal[index] = env.legal_mask()
        obs, legal = next_obs, next_legal
        filled = step + 1

    # value of the state after the last shot, used to bootstrap unfinished games
    with torch.no_grad():
        _logits, next_value = net(torch.from_numpy(obs).to(device))

    advantages, returns = gae(
        rewards[:filled],
        dones[:filled],
        values[:filled],
        next_value,
        config.gamma,
        config.gae_lambda,
    )

    # one flat batch of transitions, with advantages scaled to zero mean and unit variance
    flat = filled * count
    adv = advantages.reshape(flat)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    return _Rollout(
        obs=obs,
        legal=legal,
        flat_obs=stored_obs[:filled].reshape(flat, 4, BOARD_SIZE, BOARD_SIZE),
        flat_legal=stored_legal[:filled].reshape(flat, N_CELLS),
        actions=actions[:filled].reshape(flat),
        old_log_prob=log_probs[:filled].reshape(flat),
        advantages=adv,
        returns=returns.reshape(flat),
        finished=finished,
    )


def _ppo_update(net: ActorCritic, optimizer: torch.optim.Optimizer, batch: _Rollout, config: PPOConfig) -> None:
    net.train()
    count = batch.actions.shape[0]
    for _epoch in range(config.update_epochs):
        order = torch.randperm(count, device=batch.actions.device)
        for start in range(0, count, config.minibatch_size):
            index = order[start : start + config.minibatch_size]
            loss = ppo_loss(
                net,
                batch.flat_obs[index],
                batch.flat_legal[index],
                batch.actions[index],
                batch.old_log_prob[index],
                batch.advantages[index],
                batch.returns[index],
                config.clip,
                config.entropy_coef,
                config.value_coef,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), config.grad_clip)
            optimizer.step()


def save_ppo(path: Path, result: PPOResult) -> None:
    """Write the best PPO weights and the learning curve."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": result.best_state,
            "config": asdict(result.config),
            "best_mean_shots": result.best_mean_shots,
            "best_episode": result.best_episode,
            "episodes": result.episodes,
            "eval_mean_shots": result.eval_mean_shots,
            "train_mean_shots": result.train_mean_shots,
            "algo": "ppo",
        },
        path,
    )


def load_ppo_agent(path: Path, device: torch.device) -> PPOAgent:
    """Rebuild a greedy PPO agent from :func:`save_ppo` output."""
    payload = cast(dict[str, Any], torch.load(path, map_location="cpu", weights_only=False))
    cfg = cast(dict[str, Any], payload["config"])
    net = ActorCritic(int(cfg["channels"]), int(cfg["depth"]))
    net.load_state_dict(cast(dict[str, Tensor], payload["model_state"]))
    return PPOAgent(net, device)
