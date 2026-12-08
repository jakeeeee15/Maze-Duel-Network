from torch import nn

class MazeDuellingNetwork(nn.Module):
    def __init__(self, grid_num_size=21, actions=4):
        super().__init__()
        self.shared_block = nn.Sequential(
            nn.Conv2d(4, 32, (3, 3), padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, (3, 3), padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, (3, 3), padding=1),
            nn.ReLU(),
            nn.Flatten()
        )

        flat_dim = 64 * grid_num_size * grid_num_size

        self.value_block = nn.Sequential(
            nn.Linear(flat_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        self.advantage_block = nn.Sequential(
            nn.Linear(flat_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 4)
        )

    def forward(self, x):
        logits = self.shared_block(x)

        value = self.value_block(logits)
        adv = self.advantage_block(logits)

        q_value = value + (adv - adv.mean(dim=1, keepdim=True))
        return q_value

