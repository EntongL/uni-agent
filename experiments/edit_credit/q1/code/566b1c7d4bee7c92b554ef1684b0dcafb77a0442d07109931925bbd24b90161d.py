import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_norm_kernel(x_ptr, w_ptr, out_ptr, N, C, H, W, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * C * W
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for c in tl.static_range(C):
        offs = c * W + tl.arange(0, BLOCK_SIZE)
        xv = tl.load(x_ptr + base + offs).to(tl.float32)
        wt = tl.load(w_ptr + c)
        pos = tl.maximum(xv, 0.0)
        neg = wt * xv
        pv = tl.where(xv > 0, pos, neg)
        tl.store(out_ptr + base + offs, pv)
        acc += pv * pv
    nrm = tl.sqrt(tl.sum(acc, 0))
    for c in tl.static_range(C):
        offs = c * W + tl.arange(0, BLOCK_SIZE)
        pv = tl.load(out_ptr + base + offs).to(tl.float32)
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
        _prelu_norm_kernel[grid](x, self.pweight, out, N, C, H, W, BLOCK_SIZE=W)
        return out
