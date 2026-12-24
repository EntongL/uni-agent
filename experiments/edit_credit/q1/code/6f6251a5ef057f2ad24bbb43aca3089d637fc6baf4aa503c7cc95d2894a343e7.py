import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_min_sum_kernel(X, Out, NCOLS, CLAMP_MIN, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < NCOLS
    vals = tl.load(X + row * NCOLS + offs, mask=mask, other=0.0)
    vals = tl.maximum(vals, CLAMP_MIN)
    total = tl.sum(vals)
    tl.store(Out + row, total)


class ModelNew(torch.nn.Module):
    def __init__(self, clamp_min_value, sum_dims):
        super().__init__()
        self.clamp_min_value = clamp_min_value
        self.sum_dims = sum_dims

    def forward(self, x):
        x = x.contiguous()
        ncol = x.shape[-1]
        nrow = x.numel() // ncol
        out = torch.empty(nrow, dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(ncol)
        _clamp_min_sum_kernel[(nrow,)](x, out, ncol, self.clamp_min_value, BLOCK=BLOCK)
        return out
