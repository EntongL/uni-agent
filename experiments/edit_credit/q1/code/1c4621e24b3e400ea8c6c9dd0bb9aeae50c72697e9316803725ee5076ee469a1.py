import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_norm_kernel(x_ptr, w_ptr, out_ptr, N, H, C: tl.constexpr, W: tl.constexpr):
    row = tl.program_id(0)
    base = row * C * W
    c_offs = tl.arange(0, C)
    w_offs = tl.arange(0, W)
    offs = c_offs[:, None] * W + w_offs[None, :]
    xv = tl.load(x_ptr + base + offs).to(tl.float32)
    wt = tl.load(w_ptr + c_offs).to(tl.float32)
    wt = wt[:, None]
    pos = tl.maximum(xv, 0.0)
    neg = wt * xv
    pv = tl.where(xv > 0, pos, neg)
    nrm = tl.sqrt(tl.sum(pv * pv, 0))
    nrm = nrm[None, :]
    tl.store(out_ptr + base + offs, pv / nrm)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = init
        self.pweight = nn.Parameter(torch.full((num_parameters,), init, dtype=torch.float32))

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        x = x.contiguous()
        grid = (N * H,)
        _prelu_norm_kernel[grid](x, self.pweight, out, N, H, C, W)
        return out
