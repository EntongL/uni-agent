import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(X, IDX, OUT,
                       total, R, G,
                       x_stride, idx_stride,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    pos = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = pos < total

    # Build the output (== index) linear offset with a uniform int32 loop over
    # the R axes.  offs keeps its original flat value; it is only ever divided,
    # so every intermediate value stays <= the initial value (no overflow).
    out_off = tl.zeros([BLOCK_SIZE], tl.int32)
    offs = pos
    mult = tl.zeros([BLOCK_SIZE], tl.int32)
    for i in tl.range(0, R):
        s = tl.load(idx_stride + i)
        out_off = out_off + offs * s
        mult = mult + s
        offs = offs // mult

    # Coordinate of the gather axis within the output element.
    P = tl.load(idx_stride + G)
    axis = (pos // P) % tl.load(idx_stride + G + 1) if R > G + 1 else pos // P

    # Load the gather index and compute the source x offset.
    idx = tl.load(IDX + out_off, mask=mask, other=0)
    xg = tl.load(x_stride + G)
    src = out_off - axis * P + idx * xg

    x = tl.load(X + src, mask=mask, other=0.0)
    x = x * 2.0
    tl.store(OUT + out_off, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        x = x.contiguous()
        indices = indices.contiguous()
        out = torch.empty(indices.shape, dtype=x.dtype, device=x.device).contiguous()

        total = indices.numel()
        R = indices.dim()
        G = self.gather_dim

        x_stride = torch.tensor(x.stride(), dtype=torch.int32, device=x.device)
        idx_stride = torch.tensor(indices.stride(), dtype=torch.int32, device=indices.device)

        def grid(meta):
            return (triton.cdiv(total, meta['BLOCK_SIZE']),)

        _mul_gather_kernel[grid](
            x, indices, out,
            total, R, G,
            x_stride, idx_stride,
            BLOCK_SIZE=128,
        )
        return out
