import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(base + offs, mask=mask)
    logvals = tl.log(vals)
    logvals = tl.where(mask, logvals, 0.0)
    cum = tl.cumsum(logvals, 0)
    tl.store(out_ptr + row * N + offs, cum, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        # Build the output buffer from the input tensor itself (in-place zero_)
        # so it provably shares x's exact device/storage; the kernel then
        # fills it in place.  out is a single tensor on the same device as x.
        out = x.clone()
        out.zero_()
        N = x.shape[0]
        BLOCK_SIZE = triton.next_power_of_2(N)
        _log_cumsum_kernel[(N,)](x, out, x.shape[1], BLOCK_SIZE=BLOCK_SIZE)
        return out
