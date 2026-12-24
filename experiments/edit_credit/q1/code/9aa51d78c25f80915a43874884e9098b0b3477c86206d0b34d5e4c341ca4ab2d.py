import torch


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        grid_x, grid_y = torch.meshgrid(
            torch.linspace(-1, 1, self.grid_shape[1]), torch.linspace(-1, 1, self.grid_shape[0])
        )
        return x * grid_x.to(x.device) * grid_y.to(x.device)
