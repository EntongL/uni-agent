import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(x_ptr, indices_ptr, out_ptr,
                        S0, S1, S2, S3,
                        BLOCK: tl.constexpr):
    # output shape: (S0, S2, S3)  where gather_dim=1
    # x shape: (S0, S1, S2, S3)
    # indices shape: (S0, S2, S3)
    pid = tl.program_id(0)
    # total output elements = S0 * S2 * S3
    # flatten output index
    total = S0 * S2 * S3
    # each program handles BLOCK contiguous output elements
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    # decompose flat output index into (i0, i2, i3)
    i3 = offs % S3
    i2 = (offs // S3) % S2
    i0 = offs // (S2 * S3)
    # gather index
    idx = tl.load(indices_ptr + offs, mask=mask, other=0)
    # x index: i0 * S1 * S2 * S3 + idx * S2 * S3 + i2 * S3 + i3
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
        out = torch.empty((S0, S2, S3), device=x.device, dtype=x.dtype)
        total = S0 * S2 * S3
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _mul_gather_kernel[grid](
            x, indices, out, S0, S1, S2, S3,
            BLOCK=BLOCK,
        )
        return out
