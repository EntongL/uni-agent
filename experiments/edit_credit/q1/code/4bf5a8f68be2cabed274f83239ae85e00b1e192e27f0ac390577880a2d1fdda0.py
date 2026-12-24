import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(x_ptr, indices_ptr, out_ptr,
                        S0, S1, S2, S3, I1,
                        BLOCK: tl.constexpr):
    # x shape: (S0, S1, S2, S3)
    # indices shape: (S0, I1, S2, S3)
    # output shape: (S0, S1, S2, S3)
    # out[i0, i1, i2, i3] = 2 * x[i0, indices[i0, i1 % I1, i2, i3], i2, i3]
    pid = tl.program_id(0)
    total = S0 * S1 * S2 * S3
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    i3 = offs % S3
    i2 = (offs // S3) % S2
    i1 = (offs // (S2 * S3)) % S1
    i0 = offs // (S1 * S2 * S3)
    # index into indices: i0, i1 % I1, i2, i3
    idx_flat = i0 * (I1 * S2 * S3) + (i1 % I1) * (S2 * S3) + i2 * S3 + i3
    idx = tl.load(indices_ptr + idx_flat, mask=mask, other=0)
    x_idx = i0 * (S1 * S2 * S3) + idx * (S2 * S3) + i2 * S3 + i3
    val = tl.load(x_ptr + x_idx, mask=mask, other=0.0)
    tl.store(out_ptr + offs, val * 2.0, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        S0, S1, S2, S3 = self.input_shape
        I1 = self.index_shape[1]
        out = torch.empty((S0, S1, S2, S3), device=x.device, dtype=x.dtype)
        total = S0 * S1 * S2 * S3
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _mul_gather_kernel[grid](
            x, indices, out, S0, S1, S2, S3, I1,
            BLOCK=BLOCK,
        )
        return out
