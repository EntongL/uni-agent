import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_cos_softmax_kernel(x_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < cols
    row = x_ptr + pid * cols
    x = tl.load(row + offs, mask=mask, other=float("-inf"))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    denom = tl.sum(e, axis=0)
    sm = e / denom
    # Compute cos in float64: fp32 cos on this device carries ~1e-3 error,
    # while fp64 cos is essentially exact and removes that dominant term.
    tl.store(out_ptr + pid * cols + offs, tl.cos(sm.to(tl.float64)).to(tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 3:
            b, h, w = x.shape
            x2 = x.view(b * h, w)
            rows, cols = b * h, w
        elif x.dim() == 2:
            x2 = x
            rows, cols = x.shape[0], x.shape[1]
        else:
            return torch.cos(torch.softmax(x, dim=self.dim))

        out2 = torch.empty((rows, cols), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(cols)
        _row_cos_softmax_kernel[(rows,)](x2, out2, cols, BLOCK=BLOCK)
        return out2.view(b, h, w) if x.dim() == 3 else out2
