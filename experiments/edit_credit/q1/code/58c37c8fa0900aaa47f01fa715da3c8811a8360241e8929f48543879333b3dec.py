import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(X, IDX, OUT,
                       total, rank, gather_dim,
                       x_shape, x_stride,
                       idx_shape, idx_stride,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    pos = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = pos < total
    offs = pos.to(tl.int64)

    # Per-axis strides for the index/output tensor (row-major shape/stride).
    idx_off = tl.zeros([BLOCK_SIZE], tl.int64)
    idx_mult = tl.zeros([BLOCK_SIZE], tl.int64)
    for i in tl.range(0, rank):
        s = tl.load(idx_stride + i)
        idx_off = idx_off + offs * s
        idx_mult = idx_mult + s
        offs = offs // idx_mult

    idx_off = tl.where(mask, idx_off, 0)

    # Gather: read the index at the same position, replace the gather_dim
    # factor (which used the output coordinate) with index * x_stride[gather_dim].
    j = tl.load(IDX + idx_off, mask=mask, other=0)
    idx_factor = tl.load(idx_stride + gather_dim)
    x_factor = tl.load(x_stride + gather_dim)
    src_off = idx_off - offs * idx_factor + j * x_factor

    x = tl.load(X + src_off, mask=mask, other=0.0)
    x = x * 2.0
    tl.store(OUT + idx_off, x, mask=mask)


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

        x_shape = torch.tensor(x.shape, dtype=torch.int64, device=x.device)
        x_stride = torch.tensor(x.stride(), dtype=torch.int64, device=x.device)
        idx_shape = torch.tensor(indices.shape, dtype=torch.int64, device=indices.device)
        idx_stride = torch.tensor(indices.stride(), dtype=torch.int64, device=indices.device)

        total = indices.numel()

        def grid(meta):
            return (triton.cdiv(total, meta['BLOCK_SIZE']),)

        _mul_gather_kernel[grid](
            x, indices, out,
            total, indices.dim(), self.gather_dim,
            x_shape, x_stride,
            idx_shape, idx_stride,
            BLOCK_SIZE=128,
        )
        return out
