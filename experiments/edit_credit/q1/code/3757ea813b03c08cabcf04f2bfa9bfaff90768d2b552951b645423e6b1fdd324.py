import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_flatten_kernel(
    X, OUT,
    F, S,        # F = in_features, S = seq_length
    F2S,         # (F // 2) * S   output row length
    HFS,         # F // 2
    ROW_STRIDE,  # F * S  (contiguous input row stride)
    BLOCK_SIZE: tl.constexpr,
):
    # grid dim0 -> flat chunk id within a row, grid dim1 -> batch row n
    pid = tl.program_id(0)
    n = tl.program_id(1)

    base = pid * BLOCK_SIZE
    k = base + tl.arange(0, BLOCK_SIZE)
    # k indexes within the flattened (HFS, S) row; total per row = F2S
    mask = k < F2S

    i = k // S          # which half-feature index in [0, HFS)
    s = k - i * S       # which seq position in [0, S)

    row_base = n * ROW_STRIDE
    a_off = row_base + i * S + s                 # x[n, i, s]           -> chunks[0]
    b_off = row_base + (i + HFS) * S + s         # x[n, i + HFS, s]     -> chunks[1]

    a = tl.load(X + a_off, mask=mask)
    b = tl.load(X + b_off, mask=mask)

    # PyTorch nn.GLU(dim=1): chunks[0] * sigmoid(chunks[1])
    res = a * tl.sigmoid(b)
    tl.store(OUT + n * F2S + k, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        B, F, S = x.shape
        HFS = F // 2
        F2S = HFS * S
        ROW_STRIDE = F * S

        out = torch.empty((B, F2S), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1024
        per_row_blocks = triton.cdiv(F2S, BLOCK_SIZE)
        grid = (per_row_blocks, B)
        _glu_flatten_kernel[grid](
            x, out,
            F, S, F2S, HFS, ROW_STRIDE,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
