import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(X, IDX, OUT,
                       D, C,
                       xS, xN, xL, xK,
                       iS, iN, iK,
                       total,
                       BLOCK_SIZE: tl.constexpr):
    # torch.gather(x, dim=1, idx):  out[i, j, k] = x[i, idx[i, j, k], k] * 2.0
    # x 3-D contiguous (S, C, D):  x[i, c, k] -> i*xS + c*xN + k*xK
    # idx 3-D contiguous (S, C2, D): idx[i, j, k] -> i*iS + j*iN + k*iK
    # out 3-D contiguous (S, C2, D): out[i, j, k] -> i*(C2*D) + j*D + k  (== flat)
    # Each program owns a contiguous tile of the flat output; gather per element.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    k = offs % D
    m = offs // D
    j = m % C
    i = m // C
    idx = tl.load(IDX + offs, mask=mask)
    off_x = i * xS + idx * xN + k * xK
    val = tl.load(X + off_x, mask=mask)
    tl.store(OUT + offs, val * 2.0, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        x = x.contiguous()
        out = torch.empty_like(indices, dtype=x.dtype)
        total = out.numel()
        xS, xN, xL, xK = x.stride()
        iS, iN, iK = indices.stride()
        D = out.shape[-1]
        C = out.shape[-2]
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _mul_gather_kernel[grid](x, indices, out, D, C,
                                 xS, xN, xL, xK,
                                 iS, iN, iK,
                                 total,
                                 BLOCK_SIZE)
        return out
