import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    raw = tl.load(x_ptr + offs, mask=mask, other=1.0)
    # Guard the log domain so masked / degenerate lanes never produce NaN.
    vals = tl.where(mask, raw, 1.0)
    ln = tl.log(vals)
    # Inclusive prefix sum along the single axis, masked so only real
    # elements are written back.
    prefix = tl.cumsum(ln, axis=0)
    tl.store(out_ptr + offs, prefix, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N = x.numel()
        BLOCK_SIZE = triton.next_power_of_2(max(1, N))
        out = torch.empty_like(x)
        _log_cumsum_kernel[(1,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
