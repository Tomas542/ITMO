"""Vanilla DQN and Double DQN over a fully convolutional Q-network with masked actions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

from battleship.agents import Mask, Obs
from battleship.game import BOARD_SIZE, N_CELLS, BattleshipEnv
from battleship.play import evaluate
from battleship.seed import set_seed


@dataclass(frozen=True)
class DQNConfig:
    """Hyper-parameters of one training run."""

    seed: int = 42
    episodes: int = 20000
    n_envs: int = 32
    channels: int = 64
    depth: int = 6
    gamma: float = 0.99
    lr: float = 5e-4
    batch_size: int = 256
    buffer_size: int = 200_000
    warmup_steps: int = 5_000
    updates_per_iteration: int = 4
    target_sync_every: int = 2_000
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 300_000
    eval_every: int = 1_000
    eval_games: int = 100
    grad_clip: float = 10.0
    double: bool = True


class QNet(nn.Module):
    """Convolutions keep the 10 by 10 grid and a 1 by 1 head gives one Q-value per cell."""

    def __init__(self, channels: int = 64, depth: int = 6) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Conv2d(4, channels, 3, padding=1), nn.ReLU()]
        for _ in range(depth - 1):
            layers.extend([nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU()])
        layers.append(nn.Conv2d(channels, 1, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """``obs`` is (B, 4, 10, 10); returns (B, 100)."""
        return self.net(obs).reshape(obs.shape[0], N_CELLS)


def masked_q(q_values: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    """Set Q of already shot cells to -inf so they can never be chosen."""
    return q_values.masked_fill(~legal, float("-inf"))


class DQNAgent:
    """Greedy policy of a trained Q-network."""

    name = "DQN"

    def __init__(self, net: QNet, device: torch.device, name: str = "DQN") -> None:
        self.name = name
        self.net = net.to(device).eval()
        self.device = device

    def select(self, obs: Obs, legal: Mask) -> int:
        with torch.inference_mode():
            q = self.net(torch.from_numpy(obs).unsqueeze(0).to(self.device))
            legal_t = torch.from_numpy(legal).unsqueeze(0).to(self.device)
            return int(masked_q(q, legal_t).argmax(dim=1).item())


class ReplayBuffer:
    """Ring buffer that keeps every tensor on the training device."""

    def __init__(self, capacity: int, device: torch.device) -> None:
        self.capacity = capacity
        self.device = device
        self.obs = torch.zeros((capacity, 4, BOARD_SIZE, BOARD_SIZE), dtype=torch.uint8, device=device)
        self.next_obs = torch.zeros_like(self.obs)
        self.action = torch.zeros(capacity, dtype=torch.long, device=device)
        self.reward = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.done = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.next_legal = torch.zeros((capacity, N_CELLS), dtype=torch.bool, device=device)
        self.size = 0
        self.cursor = 0

    def add(
        self,
        obs: npt.NDArray[np.float32],
        action: npt.NDArray[np.int64],
        reward: npt.NDArray[np.float32],
        next_obs: npt.NDArray[np.float32],
        done: npt.NDArray[np.float32],
        next_legal: npt.NDArray[np.bool_],
    ) -> None:
        """Append a batch of transitions."""
        count = obs.shape[0]
        index = (torch.arange(count, device=self.device) + self.cursor) % self.capacity
        self.obs[index] = torch.from_numpy(obs.astype(np.uint8)).to(self.device)
        self.next_obs[index] = torch.from_numpy(next_obs.astype(np.uint8)).to(self.device)
        self.action[index] = torch.from_numpy(action).to(self.device)
        self.reward[index] = torch.from_numpy(reward).to(self.device)
        self.done[index] = torch.from_numpy(done).to(self.device)
        self.next_legal[index] = torch.from_numpy(next_legal).to(self.device)
        self.cursor = (self.cursor + count) % self.capacity
        self.size = min(self.size + count, self.capacity)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        """Uniform minibatch of (obs, action, reward, next_obs, done, next_legal)."""
        index = torch.randint(0, self.size, (batch_size,), device=self.device)
        return (
            self.obs[index].float(),
            self.action[index],
            self.reward[index],
            self.next_obs[index].float(),
            self.done[index],
            self.next_legal[index],
        )


def dqn_loss(
    online: QNet,
    target: QNet,
    batch: tuple[torch.Tensor, ...],
    gamma: float,
    double: bool = True,
) -> torch.Tensor:
    """TD error for one batch.

    Double DQN (``double=True``): the online net picks the next cell, the target net scores it.
    Vanilla DQN (``double=False``): the target net both picks and scores the next cell.
    """
    obs, action, reward, next_obs, done, next_legal = batch
    q = online(obs).gather(1, action.unsqueeze(1)).squeeze(1)
    chooser = online if double else target
    with torch.no_grad():
        best = masked_q(chooser(next_obs), next_legal).argmax(dim=1, keepdim=True)
        next_q = target(next_obs).gather(1, best).squeeze(1)
        target_q = reward + gamma * (1.0 - done) * next_q
    return F.smooth_l1_loss(q, target_q)


@dataclass
class TrainResult:
    """Learning curve and the best checkpoint of one run."""

    config: DQNConfig
    episodes: list[int] = field(default_factory=list)
    eval_mean_shots: list[float] = field(default_factory=list)
    train_mean_shots: list[float] = field(default_factory=list)
    best_mean_shots: float = float("inf")
    best_episode: int = 0
    best_state: dict[str, torch.Tensor] = field(default_factory=dict)


def train_dqn(
    config: DQNConfig,
    device: torch.device,
    log: Callable[[str], None] = print,
) -> TrainResult:
    """Train with parallel environments and keep the weights with the lowest eval shot count."""

    # fix every generator before the fleets and the network are created
    set_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    log(f"Алгоритм: {agent_name(config)}")

    # n_envs independent games; each seed differs so the fleets differ
    envs = [BattleshipEnv(config.seed * 1000 + index) for index in range(config.n_envs)]
    obs = np.stack([env.observation() for env in envs])
    legal = np.stack([env.legal_mask() for env in envs])

    # online net is trained; target net is a delayed copy used in the Bellman target
    online = QNet(config.channels, config.depth).to(device)
    target = QNet(config.channels, config.depth).to(device)
    target.load_state_dict(online.state_dict())
    target.eval()
    optimizer = torch.optim.Adam(online.parameters(), lr=config.lr)
    buffer = ReplayBuffer(config.buffer_size, device)

    # greedy evaluation uses a fixed set of fleets, separate from the training seeds
    eval_seeds = list(range(10_000, 10_000 + config.eval_games))
    result = TrainResult(config=config)
    finished = 0
    next_eval = config.eval_every
    env_steps = 0
    updates = 0
    recent: list[int] = []

    while finished < config.episodes:
        # linear decay of the exploration rate, then hold it at eps_end
        epsilon = max(
            config.eps_end,
            config.eps_start - (config.eps_start - config.eps_end) * env_steps / config.eps_decay_steps,
        )

        # one forward pass scores every open cell; shot cells are masked out
        with torch.inference_mode():
            q = online(torch.from_numpy(obs).to(device))
            greedy = masked_q(q, torch.from_numpy(legal).to(device)).argmax(dim=1).cpu().numpy()
        actions = greedy.astype(np.int64)

        # with probability epsilon, replace the greedy shot by a uniform legal shot
        explore = rng.random(config.n_envs) < epsilon
        for slot in np.flatnonzero(explore):
            actions[slot] = rng.choice(np.flatnonzero(legal[slot]))
        next_obs = np.empty_like(obs)
        rewards = np.zeros(config.n_envs, dtype=np.float32)
        dones = np.zeros(config.n_envs, dtype=np.float32)
        next_legal = np.empty_like(legal)

        # step all games and keep the transition that the loss will replay later
        for index, env in enumerate(envs):
            step_obs, reward, done, _info = env.step(int(actions[index]))
            next_obs[index] = step_obs
            next_legal[index] = env.legal_mask()
            rewards[index] = reward
            dones[index] = float(done)
        buffer.add(obs, actions, rewards, next_obs, dones, next_legal)
        env_steps += config.n_envs

        # a finished game is counted, then that slot starts a new fleet
        for index, env in enumerate(envs):
            if dones[index]:
                recent.append(env.shots)
                finished += 1
                next_obs[index] = env.reset()
                next_legal[index] = env.legal_mask()
        obs, legal = next_obs, next_legal

        # wait until the buffer has enough variety, then fit the online net to the Bellman target
        if buffer.size >= config.warmup_steps:
            for _ in range(config.updates_per_iteration):
                loss = dqn_loss(
                    online,
                    target,
                    buffer.sample(config.batch_size),
                    config.gamma,
                    double=config.double,
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()

                # cap the gradient so one large TD error cannot take a huge step
                nn.utils.clip_grad_norm_(online.parameters(), config.grad_clip)
                optimizer.step()
                updates += 1

                # copy the trained weights into the frozen target on a fixed schedule
                if updates % config.target_sync_every == 0:
                    target.load_state_dict(online.state_dict())

        # greedy play, no exploration: keep the weights that sink fleets in the fewest shots
        if finished >= next_eval or finished >= config.episodes:
            stats = evaluate(DQNAgent(online, device, name=agent_name(config)), eval_seeds)
            online.train()
            train_mean = float(np.mean(recent[-200:])) if recent else float("nan")
            result.episodes.append(finished)
            result.eval_mean_shots.append(stats.mean)
            result.train_mean_shots.append(train_mean)
            log(
                f"Эпизодов {finished}/{config.episodes}: eval {stats.mean:.2f} выстрелов, "
                f"train {train_mean:.2f}, eps {epsilon:.3f}, обновлений {updates}"
            )
            if stats.mean < result.best_mean_shots:
                result.best_mean_shots = stats.mean
                result.best_episode = finished
                result.best_state = {k: v.detach().cpu().clone() for k, v in online.state_dict().items()}
            next_eval = (finished // config.eval_every + 1) * config.eval_every

    # no eval improved on the initial inf, so keep the weights from the last update
    if not result.best_state:
        result.best_state = {k: v.detach().cpu().clone() for k, v in online.state_dict().items()}
    return result


def save_checkpoint(path: Path, result: TrainResult) -> None:
    """Write the best weights together with the config that built them."""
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
            "algo": "ddqn" if result.config.double else "dqn",
        },
        path,
    )


def load_agent(path: Path, device: torch.device) -> DQNAgent:
    """Rebuild a greedy agent from ``save_checkpoint`` output."""
    payload = cast(dict[str, Any], torch.load(path, map_location="cpu", weights_only=False))
    cfg = cast(dict[str, Any], payload["config"])
    net = QNet(int(cfg["channels"]), int(cfg["depth"]))
    net.load_state_dict(cast(dict[str, torch.Tensor], payload["model_state"]))
    return DQNAgent(net, device, name=agent_name_from_config(cfg))


def agent_name(config: DQNConfig) -> str:
    """Display name. The existing checkpoint without ``double`` is Double DQN."""
    return "DDQN" if config.double else "DQN"


def agent_name_from_config(cfg: dict[str, Any]) -> str:
    """Name stored in a checkpoint. Missing ``double`` means the original DDQN run."""
    return "DDQN" if bool(cfg.get("double", True)) else "DQN"
