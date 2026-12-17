"""Q-network shape, action masking, replay buffer and a short training run."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from battleship.agents import RandomAgent
from battleship.dqn import (
    DQNAgent,
    DQNConfig,
    QNet,
    ReplayBuffer,
    dqn_loss,
    load_agent,
    masked_q,
    save_checkpoint,
    train_dqn,
)
from battleship.game import N_CELLS, BattleshipEnv
from battleship.play import play_game
from battleship.seed import set_seed

CPU = torch.device("cpu")


def test_qnet_outputs_one_value_per_cell() -> None:
    net = QNet(channels=8, depth=3)
    assert net(torch.zeros(5, 4, 10, 10)).shape == (5, N_CELLS)


def test_masked_q_never_selects_shot_cells() -> None:
    q = torch.randn(3, N_CELLS)
    legal = torch.ones(3, N_CELLS, dtype=torch.bool)
    legal[:, :50] = False
    assert (masked_q(q, legal).argmax(dim=1) >= 50).all()


def test_agent_obeys_the_mask() -> None:
    set_seed(0)
    agent = DQNAgent(QNet(channels=8, depth=3), CPU)
    env = BattleshipEnv(0)
    obs = env.observation()
    for _ in range(30):
        legal = env.legal_mask()
        action = agent.select(obs, legal)
        assert legal[action]
        obs, _reward, done, _info = env.step(action)
        if done:
            break


def test_replay_buffer_wraps_around() -> None:
    buffer = ReplayBuffer(4, CPU)
    for _ in range(3):
        buffer.add(
            np.ones((2, 4, 10, 10), dtype=np.float32),
            np.array([1, 2], dtype=np.int64),
            np.array([0.5, 1.0], dtype=np.float32),
            np.ones((2, 4, 10, 10), dtype=np.float32),
            np.zeros(2, dtype=np.float32),
            np.ones((2, N_CELLS), dtype=np.bool_),
        )
    assert buffer.size == 4
    obs, action, *_rest = buffer.sample(3)
    assert obs.shape == (3, 4, 10, 10)
    assert action.shape == (3,)


def test_loss_is_finite_and_has_gradient() -> None:
    online = QNet(channels=8, depth=3)
    target = QNet(channels=8, depth=3)
    batch = (
        torch.rand(4, 4, 10, 10),
        torch.randint(0, N_CELLS, (4,)),
        torch.rand(4),
        torch.rand(4, 4, 10, 10),
        torch.tensor([0.0, 0.0, 1.0, 0.0]),
        torch.ones(4, N_CELLS, dtype=torch.bool),
    )
    loss = dqn_loss(online, target, batch, 0.99)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in online.parameters())


def test_vanilla_uses_target_argmax_and_double_uses_online() -> None:
    torch.manual_seed(0)
    online = QNet(channels=8, depth=2)
    target = QNet(channels=8, depth=2)
    with torch.no_grad():
        target.net[0].weight.add_(3.0)
    legal = torch.ones(2, N_CELLS, dtype=torch.bool)
    legal[:, 80:] = False
    batch = (
        torch.rand(2, 4, 10, 10),
        torch.tensor([3, 4]),
        torch.tensor([0.2, -0.05]),
        torch.rand(2, 4, 10, 10),
        torch.tensor([0.0, 0.0]),
        legal,
    )
    _obs, _action, reward, next_obs, done, next_legal = batch
    with torch.no_grad():
        online_best = masked_q(online(next_obs), next_legal).argmax(dim=1)
        target_best = masked_q(target(next_obs), next_legal).argmax(dim=1)
    assert not torch.equal(online_best, target_best)
    online_q = target(next_obs).detach().gather(1, online_best.unsqueeze(1)).squeeze(1)
    target_q = target(next_obs).detach().gather(1, target_best.unsqueeze(1)).squeeze(1)
    assert not torch.allclose(online_q, target_q)
    loss_double = dqn_loss(online, target, batch, 0.99, double=True)
    loss_vanilla = dqn_loss(online, target, batch, 0.99, double=False)
    assert torch.allclose(loss_double.detach(), _expected_td(online, target, batch, 0.99, online_best))
    assert torch.allclose(loss_vanilla.detach(), _expected_td(online, target, batch, 0.99, target_best))
    assert not torch.allclose(loss_double, loss_vanilla)


def _expected_td(
    online: QNet,
    target: QNet,
    batch: tuple[torch.Tensor, ...],
    gamma: float,
    best: torch.Tensor,
) -> torch.Tensor:
    obs, action, reward, next_obs, done, _legal = batch
    with torch.no_grad():
        q = online(obs).gather(1, action.unsqueeze(1)).squeeze(1)
        next_q = target(next_obs).gather(1, best.unsqueeze(1)).squeeze(1)
        backup = reward + gamma * (1.0 - done) * next_q
        return torch.nn.functional.smooth_l1_loss(q, backup)


def test_short_training_run_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    config = DQNConfig(
        seed=1,
        episodes=4,
        n_envs=4,
        channels=8,
        depth=3,
        batch_size=16,
        buffer_size=2000,
        warmup_steps=40,
        eval_every=2,
        eval_games=2,
    )
    result = train_dqn(config, CPU, log=lambda _text: None)
    assert result.episodes
    assert result.best_state
    path = tmp_path / "model.pt"
    save_checkpoint(path, result)
    record = play_game(load_agent(path, CPU), 5)
    assert 20 <= len(record.shots) <= N_CELLS
    assert len(play_game(RandomAgent(0), 5).shots) >= 20
