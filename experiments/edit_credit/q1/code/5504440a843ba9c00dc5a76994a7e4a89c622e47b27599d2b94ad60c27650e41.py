import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_norm_kernel(x_ptr, w_ptr, out_ptr, N, C, H, W, TOTAL, CSTRIDE: tl.constexpr):
    # fixed grid; each program strides over (n,h,w) vectors
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    wt = tl.load(w_ptr).to(tl.float32)
    c_offs = tl.arange(0, CSTRIDE)
    for row in tl.range(pid, TOTAL, nprog):
        # row = ((n*H)+h)*W + w
        w = row % W
        tmp = row // W
        h = tmp % H
        n = tmp // H
        base = n * C * H * W + h * W + w
        offs = base + c_offs * (H * W)
        xv = tl.load(x_ptr + offs).to(tl.float32)
        pv = tl.where(xv > 0, xv, wt * xv)
        nrm = tl.sqrt(tl.sum(pv * pv, 0))
        tl.store(out_ptr + offs, pv / nrm)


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
        total = N * H * W
        grid = (256,)
        _prelu_norm_kernel[grid](x, self.pweight, out, N, C, H, W, total, C)
        return out
