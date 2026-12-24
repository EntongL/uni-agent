import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_kernel(x_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))
    cur_max = tl.max(vals, 0)
    # first-occurrence argmax: element equal to max and not masked
    is_first = (vals == cur_max) & mask
    cur_idx = tl.min(tl.where(is_first, offs, N), 0)
    out = tl.rsqrt(cur_idx.to(tl.float32) + 1e-10)
    tl.store(out_ptr + row, out)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        BLOCK_SIZE = triton.next_power_of_2(N)
        out = torch.empty((M,), device=x.device, dtype=torch.float32)
        _argmax_rsqrt_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        if self.keepdim:
            out = out.view(M, 1)
        return out
