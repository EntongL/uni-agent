import torch
import triton
import triton.language as tl


@triton.jit
def _logsumexp_diag_kernel(x_ptr, out_ptr, height, width, BLOCK_H: tl.constexpr):
    b = tl.program_id(0)
    d = tl.program_id(1)
    base = x_ptr + b * height * width
    offs = tl.arange(0, BLOCK_H)
    mask = offs < height
    vals = tl.load(base + offs * width + d, mask=mask, other=float('-inf'))
    m = tl.max(vals)
    s = tl.sum(tl.exp(vals - m))
    result = m + tl.log(s)
    tl.store(out_ptr + b * width + d, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, height, width = x.shape
        out = torch.empty(batch, width, dtype=x.dtype, device=x.device)
        BLOCK_H = triton.next_power_of_2(height)
        _logsumexp_diag_kernel[(batch, width)](x, out, height, width, BLOCK_H=BLOCK_H)
        return out
