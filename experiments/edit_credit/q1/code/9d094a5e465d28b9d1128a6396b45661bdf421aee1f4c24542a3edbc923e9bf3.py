import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_einsum_kernel(x_ptr, out_ptr, N, H, W, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    i = pid // (H * W)
    rem = pid % (H * W)
    j = rem // W
    k = rem % W
    acc = tl.full([BLOCK_N], float('-inf'), dtype=tl.float32)
    for n0 in range(0, N, BLOCK_N):
        n_off = n0 + tl.arange(0, BLOCK_N)
        n_mask = n_off < N
        base = ((i * N + n_off) * H + j) * W + k
        vals = tl.load(x_ptr + base, mask=n_mask, other=float('-inf'))
        acc = tl.maximum(acc, vals)
    tl.store(out_ptr + j * W + k, tl.max(acc, axis=0))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty((H, W), device=x.device, dtype=torch.float32)
        grid = (C * H * W,)
        _max_einsum_kernel[grid](x, out, N, H, W, BLOCK_N=4)
        return out
