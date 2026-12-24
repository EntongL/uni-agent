import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(X, IDX, OUT,
                       # element strides
                       SO,          # out/indices row (n,k) stride == ML (contiguous)
                       GATHER_STRIDE,  # x.stride(1) == D*M*L
                       ML,          # elements per (m,l) row
                       BLOCK: tl.constexpr):
    r = tl.program_id(0)            # flattened (n,k) row index
    c = tl.program_id(1)            # (m,l) tile index

    offs = c * BLOCK + tl.arange(0, BLOCK)
    idx = tl.load(IDX + r * SO + offs)
    val = tl.load(X + r * GATHER_STRIDE + idx * GATHER_STRIDE + offs) * 2.0
    tl.store(OUT + r * SO + offs, val)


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
        SO = ML
        GS = D * ML
        rows = N * K

        # pick BLOCK so rows * cdiv(ML, BLOCK) <= 65535
        BLOCK = 256
        while BLOCK < ML and rows * triton.cdiv(ML, BLOCK) > 65535:
            BLOCK *= 2
        ncol = triton.cdiv(ML, BLOCK)

        grid = (rows, ncol)
        _mul_gather_kernel[grid](
            x, indices, out,
            SO=SO, GATHER_STRIDE=GS, ML=ML,
            BLOCK=BLOCK,
        )
        return out
