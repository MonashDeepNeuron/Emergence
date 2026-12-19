import gymnasium
import torch as th
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class RoverFeaturesExtractor(BaseFeaturesExtractor):
    """
    CNN for observation["map"] + MLP for observation["vector"], concatenated into one feature for the PPO actor and critic.

    the map arrives in [0, 1] (SB3 divides the uint8 map by 255 before forward, normalize_images=True).
    three 3x3 stride-2 convs: 65 x 90 -> 9 x 12 (a 3x3 window at stride 2 still sees every 0.2 m pixel),
    then a 1x1 conv squeezes to 8 channels so the flattened size is small (8 x 9 x 12 = 864) while keeping
    WHERE things are, which a world-aligned map needs (global pooling would throw that away).
    ~0.13M params and ~4.5M multiply-adds per map, vs ~1.87M params and ~60M for the previous 4-conv version.
    """

    def __init__(self, observation_space: gymnasium.spaces.Dict, cnn_output_dim: int = 128, mlp_output_dim: int = 64):
        super().__init__(observation_space, features_dim = cnn_output_dim + mlp_output_dim)
        map_shape = observation_space["map"].shape
        n_vector = observation_space["vector"].shape[0] # type: ignore

        self.cnn = nn.Sequential(
            nn.Conv2d(map_shape[0], 16, kernel_size = 3, stride = 2, padding = 1), nn.ReLU(), # type: ignore
            nn.Conv2d(16, 32, kernel_size = 3, stride = 2, padding = 1), nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size = 3, stride = 2, padding = 1), nn.ReLU(),
            nn.Conv2d(32, 8, kernel_size = 1), nn.ReLU(),
            nn.Flatten(),
        )
        with th.no_grad(): # flattened size from one dummy pass
            n_flatten = self.cnn(th.zeros((1, *map_shape))).shape[1] # type: ignore
        self.cnn_linear = nn.Sequential(nn.Linear(n_flatten, cnn_output_dim), nn.ReLU())
        self.mlp = nn.Sequential(nn.Linear(n_vector, 64), nn.ReLU(), nn.Linear(64, mlp_output_dim), nn.ReLU())

    def forward(self, observations: dict[str, th.Tensor]) -> th.Tensor:
        return th.cat([self.cnn_linear(self.cnn(observations["map"])), self.mlp(observations["vector"])], dim = 1)
