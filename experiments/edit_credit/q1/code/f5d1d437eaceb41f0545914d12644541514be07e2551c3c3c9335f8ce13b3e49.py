import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _log2_log_softmax_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(x_ptr + base + cols, mask=mask, other=float("-inf"))
    vals = tl.math.log2(vals)
    row_max = tl.max(vals, axis=0)
    expv = tl.exp(vals - row_max)
    expv = tl.where(mask, expv, 0.0)
    total = tl.sum(expv, axis=0)
    lse = row_max + tl.math.log(total)
    res = vals - lse
    tl.store(out_ptr + base + cols, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        grid = (M,)
        BLOCK_N = triton.next_power_of_2(N)
        _log2_log_softmax_kernel[grid](x, out, N, BLOCK_N=BLOCK_N, num_warps=8)
        return out


def get_inputs():
    batch_size = 128
    num_features = 32
    return [torch.rand(batch_size, num_features) + 1e-6]


def get_init_inputs():
    return [32, 1]
