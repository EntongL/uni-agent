import torch
import triton
import triton.language as tl


@triton.jit
def _logsumexp_diag_kernel(x_ptr, out_ptr, height, width, BLOCK_W: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * width
    offs = tl.arange(0, BLOCK_W)
    mask = offs < width
    vals = tl.load(base + offs, mask=mask, other=float('-inf'))
    m = tl.max(vals)
    s = tl.sum(tl.exp(vals - m))
    result = m + tl.log(s)
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        height, width = x.shape
        out = torch.empty(height, dtype=x.dtype, device=x.device)
        BLOCK_W = triton.next_power_of_2(width)
        _logsumexp_diag_kernel[(height,)](x, out, height, width, BLOCK_W=BLOCK_W)
        return out
