import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_kernel(X, OUT,
                         M, N,
                         BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N

    max_val = tl.full((), float('-inf'), tl.float32)
    max_idx = tl.full((), 0, tl.int32)

    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        vals = tl.load(base + offs, mask=mask, other=float('-inf'))
        cur_max = tl.max(vals)
        # tie-break: keep first (smallest index) occurrence
        is_new = (vals > max_val) & mask
        cur_idx = tl.max(tl.where(is_new, offs, 0))
        has_new = tl.max(tl.where(is_new, 1, 0))
        if has_new == 1:
            max_val = cur_max
            max_idx = cur_idx

    # keepdim=True -> output shape [M, 1]
    o = OUT + row
    res = max_idx.to(tl.float32) + 1e-10
    tl.store(o, 1.0 / tl.sqrt(res))


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M = x.size(0)
        N = x.size(-1)
        out = torch.empty((M, 1), device=x.device, dtype=torch.float32)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _argmax_rsqrt_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return [get_inputs()[0].size()[1]]
