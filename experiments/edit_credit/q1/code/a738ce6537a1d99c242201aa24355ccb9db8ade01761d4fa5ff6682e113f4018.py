import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(X, IDX, OUT,
                       # contiguous row strides (element units)
                       SX, SO,
                       # gather-dim stride of x (x.stride(1)); out is contiguous so
                       # the (m,l) tail is contiguous in both x and out.
                       GATHER_STRIDE,
                       # number of (m,l) elements per row (M*L)
                       ML,
                       BLOCK: tl.constexpr):
    r = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < ML

    # gather index for this (m,l) element within the row
    idx = tl.load(IDX + r * SO + offs, mask=mask, other=0)

    # pointer offset for x: r*(ML*D) + idx*D*M*L + offs  (D*M*L == GATHER_STRIDE)
    xo = r * ML * GATHER_STRIDE + idx * GATHER_STRIDE + offs
    # out is contiguous: r*ML + offs
    val = tl.load(X + xo, mask=mask, other=0.0) * 2.0
    tl.store(OUT + r * ML + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        # x shape: (N, D, M, L) with gather_dim == 1
        N, D, M, L = x.shape
        # indices shape: (N, K, M, L)
        K = indices.shape[1]

        out = torch.empty(indices.shape, dtype=x.dtype, device=x.device)

        ML = M * L
        rows = N * K
        SX = D * ML          # x row (n) stride
        SO = ML              # indices/out row (n,k) stride
        GS = D * ML          # x.stride(1)

        BLOCK = 1024
        while BLOCK < ML and (rows * triton.cdiv(ML, BLOCK)) > 65535:
            BLOCK *= 2

        grid = (rows * triton.cdiv(ML, BLOCK),)
        _mul_gather_kernel[grid](
            x, indices, out,
            SX=SX, SO=SO, GATHER_STRIDE=GS, ML=ML,
            BLOCK=BLOCK,
        )
        return out
