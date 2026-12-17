"""Actor-critic shapes, the action mask and one clipped update."""

from __future__ import annotations

import torch
from torch.distributions import Categorical

from battleship.game import N_CELLS, BattleshipEnv
from battleship.ppo import ActorCritic, PPOAgent, masked_logits, ppo_loss
from battleship.seed import set_seed

CPU = torch.device("cpu")


def test_actor_critic_shapes() -> None:
    net = ActorCritic(channels=8, depth=2)
    logits, value = net(torch.zeros(3, 4, 10, 10))
    assert logits.shape == (3, N_CELLS)
    assert value.shape == (3,)


def test_sampled_and_greedy_actions_are_legal() -> None:
    set_seed(0)
    net = ActorCritic(channels=8, depth=2)
    obs = torch.zeros(4, 4, 10, 10)
    legal = torch.zeros(4, N_CELLS, dtype=torch.bool)
    legal[:, 90:] = True
    logits, _value = net(obs)
    actions = Categorical(logits=masked_logits(logits, legal)).sample((32,))
    assert torch.all(actions >= 90)
    agent = PPOAgent(net, CPU)
    env = BattleshipEnv(0)
    observation = env.observation()
    for _ in range(20):
        mask = env.legal_mask()
        action = agent.select(observation, mask)
        assert mask[action]
        observation, _reward, done, _info = env.step(action)
        if done:
            break


def test_one_clipped_update_is_finite_and_moves_weights() -> None:
    torch.manual_seed(0)
    net = ActorCritic(channels=8, depth=2)
    count = 32
    obs = torch.randn(count, 4, 10, 10)
    legal = torch.ones(count, N_CELLS, dtype=torch.bool)
    legal[:, :40] = False
    with torch.no_grad():
        logits, _value = net(obs)
        dist = Categorical(logits=masked_logits(logits, legal))
        actions = dist.sample()
        old_log_prob = dist.log_prob(actions)
    advantages = torch.randn(count)
    returns = torch.randn(count)
    before = [parameter.detach().clone() for parameter in net.parameters()]
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-4)
    loss = ppo_loss(net, obs, legal, actions, old_log_prob, advantages, returns, 0.2, 0.01, 0.5)
    assert torch.isfinite(loss)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    assert any(not torch.equal(old, parameter) for old, parameter in zip(before, net.parameters(), strict=True))
    next_logits, next_value = net(obs)
    assert torch.isfinite(next_logits).all()
    assert torch.isfinite(next_value).all()
