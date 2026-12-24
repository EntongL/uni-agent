import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(X, W, OUT, N,
                       NCHUNK: tl.constexpr,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xf = tl.load(X + offs, mask=mask)
    xf = tl.where(mask, xf, 0.0)
    # Stable tanh in fp32 (no overflow in fp16/bf16/fp32/fp64):
    # e2 = exp(2|t|) is finite (>=1) for all finite t, so (e2-1)/(e2+1) is in
    # [0,1) with no divide-by-zero, and sign(xf) restores the full range [-1,1].
    e2 = tl.exp(2.0 * tl.abs(xf.to(tl.float32))).to(X.dtype.element_ty)
    m = (e2 - 1.0) / (e2 + 1.0)
    th = tl.where(xf >= 0.0, m, -m)
    # PReLU: out = relu(th) + w[c] * min(th, 0), with w broadcast per channel.
    w = tl.load(W + (offs % NCHUNK), mask=mask).to(X.dtype.element_ty)
    res = tl.maximum(th, 0.0) + w * tl.minimum(th, 0.0)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)

    def forward(self, x):
        xc = x.contiguous()
        N = xc.numel()
        out = torch.empty_like(xc)
        w = self.prelu.weight.detach().contiguous().float()
        c = x.shape[1]
        HW = x.shape[2] * x.shape[3]
        NCHUNK = c * HW
        x3 = xc.view(-1).float()
        o3 = out.view(-1).float()
        BLOCK_SIZE = 1024
        grid = ((N + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        if grid[0] > 65535:
            BLOCK_SIZE = triton.cdiv(N, 65535)
            grid = ((N + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _tanh_prelu_kernel[grid](x3, w, o3, N,
                                 NCHUNK=NCHUNK, BLOCK_SIZE=BLOCK_SIZE)
        return out
