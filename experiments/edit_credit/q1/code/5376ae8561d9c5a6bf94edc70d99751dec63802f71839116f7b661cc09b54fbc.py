import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_glu_fused(X_ptr, OUT_ptr,
                    M, H, total_out,
                    BLOCK_SIZE: tl.constexpr):
    """
    Fused ceil + GLU kernel.
    x has shape (M, 2*H). Output has shape (M, H).
    out[i, j] = ceil(x[i, j]) * sigmoid(ceil(x[i, j+H]))
    We flatten output to 1D of size M*H and process with blocks.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_out

    # Convert flat output index to (m, n) where n is in [0, H)
    m = offs // H
    n = offs % H

    # Input indices: x[m, n] and x[m, n + H]
    in1_idx = m * (2 * H) + n
    in2_idx = m * (2 * H) + n + H

    x1 = tl.load(X_ptr + in1_idx, mask=mask, other=0.0)
    x2 = tl.load(X_ptr + in2_idx, mask=mask, other=0.0)

    x1 = tl.ceil(x1)
    x2 = tl.ceil(x2)

    result = x1 * tl.sigmoid(x2)

    tl.store(OUT_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        H = N // 2
        total_out = M * H
        out = torch.empty((M, H), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(total_out, BLOCK_SIZE),)
        _ceil_glu_fused[grid](x, out, M, H, total_out, BLOCK_SIZE=BLOCK_SIZE)
        return out
