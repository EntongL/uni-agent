import torch
import triton
import triton.language as tl


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, arange_start, arange_end, arange_step):
        super().__init__()
        self.input_dim = input_dim
        self.arange_start = arange_start
        self.arange_end = arange_end
        self.arange_step = arange_step

    def forward(self, x):
        sorted_indices = torch.argsort(x, dim=-1)
        arange_tensor = torch.arange(self.arange_start, self.arange_end,
                                     self.arange_step, device=x.device)
        return arange_tensor[sorted_indices]
