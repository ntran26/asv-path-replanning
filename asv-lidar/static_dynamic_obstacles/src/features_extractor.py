"""Features extractor of the policy networks: the observation branches are encoded and joined.

Each target slot is multiplied by its presence bit before it is encoded, because zero is a valid
bearing and speed, and an empty slot would look like a vessel.  All slots share one encoder, so more
targets need no new architecture.
"""

from __future__ import annotations

from typing import Dict

import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

import constants as cfg
from observation import CONTEXT_FEATURES, PREVIOUS_ACTION_FEATURES, PRESENCE_INDEX


def _mlp(in_dim: int, hidden, out_dim: int) -> nn.Sequential:
    layers = []
    prev = in_dim
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        prev = h
    layers += [nn.Linear(prev, out_dim), nn.ReLU()]
    return nn.Sequential(*layers)


class ASVFeaturesExtractor(BaseFeaturesExtractor):
    """Encodes the dictionary observation into one feature vector.

    `lidar`, `boundary`, `ego`, `path` and the previous action pass through a small MLP; each
    `target` slot and its `context` share a presence gate and an encoder.
    """

    def __init__(self, observation_space: gym.spaces.Dict, *,
                 slot_hidden=cfg.SLOT_ENCODER_HIDDEN,
                 slot_embed: int = cfg.SLOT_EMBED_DIM,
                 scene_hidden: int = cfg.SCENE_ENCODER_HIDDEN,
                 n_slots: int | None = None,
                 n_features: int = cfg.TARGET_FEATURES) -> None:
        self.n_features = int(n_features)
        target_width = int(observation_space["target"].shape[0])
        if self.n_features <= PRESENCE_INDEX or target_width % self.n_features:
            raise ValueError("target space width must be a multiple of valid slot features")
        inferred_slots = target_width // self.n_features
        self.n_slots = inferred_slots if n_slots is None else int(n_slots)
        if self.n_slots != inferred_slots:
            raise ValueError("n_slots does not match the target observation space")
        # Original spaces remain readable for explicit baseline construction;
        # a v2 checkpoint still cannot be used with a v3 environment.
        self.has_context = "context" in observation_space.spaces
        if self.has_context:
            expected_context = self.n_slots * CONTEXT_FEATURES + PREVIOUS_ACTION_FEATURES
            if observation_space["context"].shape != (expected_context,):
                raise ValueError("context width does not match the target slots")

        scene_dim = sum(
            int(observation_space[k].shape[0])
            for k in ("lidar", "boundary", "ego", "path")
        )
        if self.has_context:
            scene_dim += PREVIOUS_ACTION_FEATURES
        super().__init__(observation_space,
                         features_dim=scene_hidden + slot_embed * self.n_slots)

        self.scene_net = _mlp(scene_dim, (scene_hidden,), scene_hidden)
        # One encoder shared by all target slots
        self.slot_encoder = _mlp(
            self.n_features + (CONTEXT_FEATURES if self.has_context else 0),
            slot_hidden, slot_embed)

    def forward(self, observations: Dict[str, torch.Tensor]) -> torch.Tensor:
        scene_inputs = [
            observations["lidar"],
            observations["boundary"],
            observations["ego"],
            observations["path"],
        ]
        if self.has_context:
            scene_inputs.append(observations["context"][:, -PREVIOUS_ACTION_FEATURES:])
        scene = torch.cat(scene_inputs, dim=1)
        scene_feat = self.scene_net(scene)

        slots = observations["target"].reshape(-1, self.n_slots, self.n_features)
        presence = slots[..., PRESENCE_INDEX].unsqueeze(-1)
        if self.has_context:
            slot_context = observations["context"][:, :-PREVIOUS_ACTION_FEATURES].reshape(
                -1, self.n_slots, CONTEXT_FEATURES)
            slots = torch.cat((slots, slot_context), dim=-1)

        # Gate the input as well as the output, so that an empty slot contributes nothing.
        embedded = self.slot_encoder(slots * presence) * presence
        target_feat = embedded.reshape(embedded.shape[0], -1)

        return torch.cat([scene_feat, target_feat], dim=1)


def policy_kwargs(**kwargs) -> dict:
    """Ready-made `policy_kwargs` for SB3.

        model = SAC("MultiInputPolicy", env, policy_kwargs=policy_kwargs())
    """
    return {
        "features_extractor_class": ASVFeaturesExtractor,
        "features_extractor_kwargs": dict(kwargs),
    }
