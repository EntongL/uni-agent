import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_all_kernel(x_ptr, all_out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # Compute the sample standard deviation (unbiased, matching torch.std)
    # of the flattened input, then torch.all(std) == (std != 0).
    start = tl.program_id(0) * BLOCK_SIZE
    offs = start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    diff = tl.where(mask, x - mean, 0.0)
    sq = diff * diff
    ss = tl.sum(sq, axis=0)
    # sample std (ddof=1): sqrt(sum((x-mean)^2) / (N-1))
    std = tl.sqrt(ss / (N - 1))
    is_all = std != 0.0
    tl.store(all_out_ptr, is_all)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        xf = x.reshape(-1).to(torch.float32)
        N = xf.numel()
        all_out = torch.empty((), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _std_all_kernel[grid](xf, all_out, N, BLOCK_SIZE=BLOCK_SIZE)
        return all_out


def get_inputs():
    batch_size = 16
    height, width = 32, 32
    return [torch.randn(batch_size, height, width)]


def get_init_inputs():
    return []
