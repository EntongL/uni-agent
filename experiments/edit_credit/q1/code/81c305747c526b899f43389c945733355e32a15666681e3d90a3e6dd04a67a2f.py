import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool_gelu_tanh_kernel(
    in_ptr,
    out_ptr,
    N, C, L,
    OL,
    BLOCK_C: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_l = tl.program_id(2)

    c_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    l_off = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)

    c_mask = c_off < C
    l_mask = l_off < L
    cmask2d = c_mask[:, None] & l_mask[None, :]

    base = pid_n * (C * L)
    x0 = tl.load(in_ptr + base + c_off[:, None] * L + 2 * l_off[None, :], mask=cmask2d, other=0.0)
    x1 = tl.load(in_ptr + base + c_off[:, None] * L + (2 * l_off + 1)[None, :], mask=cmask2d, other=0.0)
    m = (x0 + x1) * 0.5
    m = tl.maximum(m, -0.5)
    r = 0.5 * m * (1.0 + tl.erf(m * 0.70710678118654752440))

    out_off = pid_n * (C * OL) + c_off[:, None] * OL + l_off[None, :]
    tl.store(out_ptr + out_off, r, mask=cmask2d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, L = x.shape
        OL = L // 2
        out = torch.empty((N, C, OL), dtype=x.dtype, device=x.device)

        BLOCK_C = 64
        BLOCK_L = 16

        grid = (
            N,
            triton.cdiv(C, BLOCK_C),
            triton.cdiv(L, BLOCK_L),
        )
        _avgpool_gelu_tanh_kernel[grid](
            x, out,
            N, C, L, OL,
            BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L,
        )
        return out
