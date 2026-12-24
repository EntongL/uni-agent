import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_all_kernel(x_ptr, std_out_ptr, all_out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # x is a scalar (0-dim tensor) after torch.std(x); load its single value.
    x = tl.load(x_ptr)
    # torch.all(scalar) -> bool(scalar) == (scalar != 0)
    is_all = (x != 0.0)
    tl.store(std_out_ptr, x)
    tl.store(all_out_ptr, is_all)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # torch.std(x) -> 0-dim float tensor (sample std, unbiased=True)
        std_x = torch.std(x)
        # torch.all(std_x) -> 0-dim bool tensor; computed in Triton
        std_f = std_x.to(torch.float32)
        std_out = torch.empty((), dtype=torch.float32, device=x.device)
        all_out = torch.empty((), dtype=torch.bool, device=x.device)
        _std_all_kernel[(1,)](std_f, std_out, all_out, 1, BLOCK_SIZE=1)
        return all_out


def get_inputs():
    batch_size = 16
    height, width = 32, 32
    return [torch.randn(batch_size, height, width)]


def get_init_inputs():
    return []
