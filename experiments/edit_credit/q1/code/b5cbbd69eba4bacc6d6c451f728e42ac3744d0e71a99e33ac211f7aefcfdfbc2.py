import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_mean_row_kernel(X, Out, D, BLOCK_SIZE: tl.constexpr):
    # X: [B, D] contiguous. out[i, j] = softmax(X[i], dim=1)[i, j] / D
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D

    xptr = X + pid * D + offs
    x = tl.load(xptr, mask=mask, other=float('-inf'))
    x = x.to(tl.float32)

    m = tl.max(x, axis=0)
    m = tl.where(m == float('-inf'), 0.0, m)
    e = tl.exp(x - m)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    res = (e / (D * s)).to(Out.dtype.element_ty)

    tl.store(Out + pid * D + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if x.dim() >= 2:
            B = x.shape[0]
            D = x.numel() // B
            flat = x.view(B, D)
            out = torch.empty_like(flat)
            BLOCK_SIZE = triton.next_power_of_2(D)
            _softmax_mean_row_kernel[(B,)](flat, out, D, BLOCK_SIZE=BLOCK_SIZE)
            return out.view(shape)
        else:
            return torch.mean(torch.softmax(x, dim=self.dim), dim=self.dim)
