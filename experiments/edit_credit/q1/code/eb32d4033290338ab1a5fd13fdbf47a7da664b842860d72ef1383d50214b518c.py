import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_glu_kernel(XP, OUT,
                     M, C, INNER,
                     BM: tl.constexpr, BC: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rc = pid_c * BC + tl.arange(0, BC)

    row_mask = rm < M
    col_mask = rc < INNER
    mask2d = row_mask[:, None] & col_mask[None, :]

    # left half a at (row, c), right half b at (row, c + INNER)
    a_ptrs = XP + rm[:, None] * C + rc[None, :]
    b_ptrs = XP + rm[:, None] * C + (rc[None, :] + INNER)

    a = tl.load(a_ptrs, mask=mask2d, other=0.0)
    b = tl.load(b_ptrs, mask=mask2d, other=0.0)

    # torch.ceil elementwise
    a_c = tl.ceil(a)
    b_c = tl.ceil(b)

    # GLU: a * sigmoid(b)
    sig = tl.sigmoid(b_c)
    res = a_c * sig

    optrs = OUT + rm[:, None] * INNER + rc[None, :]
    tl.store(optrs, res, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, C = x.shape
        INNER = C // 2
        out = torch.empty((M, INNER), device=x.device, dtype=x.dtype)

        BM = 16
        BC = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(INNER, BC))
        _ceil_glu_kernel[grid](x, out, M, C, INNER, BM=BM, BC=BC)
        return out
