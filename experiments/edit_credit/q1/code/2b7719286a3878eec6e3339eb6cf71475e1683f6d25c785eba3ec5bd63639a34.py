import torch


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        grid_x, grid_y = torch.meshgrid(x, y)
        isin_values = torch.isin(grid_x, values)
        return isin_values
