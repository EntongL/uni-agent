import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_partial_kernel(x_ptr, out_ptr,
                         dim_size, inner_size,
                         BLOCK: tl.constexpr):
    # program_id(0) indexes (row, dim-chunk) pairs
    pid = tl.program_id(0)
    nchunks = (dim_size + BLOCK - 1) // BLOCK
    row = pid // nchunks
    chunk = pid % nchunks

    outer = row // inner_size
    inner = row % inner_size

    d0 = chunk * BLOCK
    offs = d0 + tl.arange(0, BLOCK)
    mask = offs < dim_size
    ptrs = ((outer * dim_size + offs) * inner_size + inner).to(tl.int64)
    v = tl.load(x_ptr + ptrs, mask=mask, other=0.0)
    s = tl.sum(v)

    ooff = (outer * inner_size + inner).to(tl.int64)
    tl.store(out_ptr + ooff * nchunks + chunk, s)


class ModelNew(nn.Module):
    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        ndim = x.dim()
        d = self.dim % ndim

        shape = x.shape
        outer_size = 1
        for i in range(d):
            outer_size *= shape[i]
        dim_size = shape[d]
        inner_size = 1
        for i in range(d + 1, ndim):
            inner_size *= shape[i]

        n_rows = outer_size * inner_size
        BLOCK = 256
        nchunks = (dim_size + BLOCK - 1) // BLOCK

        partial = torch.empty(
            (outer_size, inner_size, nchunks),
            dtype=torch.float32, device=x.device,
        )
        grid = (n_rows * nchunks,)
        _mean_partial_kernel[grid](
            x, partial,
            dim_size, inner_size,
            BLOCK=BLOCK,
            num_warps=4,
        )

        out = torch.sum(partial, dim=2) / dim_size
        out = out.to(x.dtype)
        out_shape = list(shape[:d]) + list(shape[d + 1:])
        return out.view(out_shape)
