import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool_gelu_kernel(
    x_ptr,          # (N, C, L) contiguous fp32
    out_ptr,        # (N, C, L//2)
    N, C, L,
    C_L,            # C * L
    L_half,         # L // 2
    C_Lhalf,        # C * L_half
    K_TOK: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_l = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_n = tl.program_id(2)

    lo = pid_l * K_TOK
    hi = lo + K_TOK

    offs_t = lo + tl.arange(0, K_TOK)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_n = pid_n

    in_mask = (offs_t < L_half) & (offs_c < C)
    base = offs_n * C_L + offs_c * L

    xeven = tl.load(x_ptr + base + 2 * offs_t, mask=in_mask, other=0.0)
    xodd = tl.load(x_ptr + base + 2 * offs_t + 1, mask=in_mask, other=0.0)
    m = (xeven + xodd) * 0.5

    m3 = m * m * m
    inner = 0.7978845608028654 * (m + 0.044715 * m3)
    th = tl.sigmoid(2.0 * inner)
    gelu = 0.5 * m * (1.0 + th)

    obase = offs_n * C_Lhalf + offs_c * L_half
    tl.store(out_ptr + obase + offs_t, gelu, mask=in_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, L = x.shape
        L_half = L // 2
        out = torch.empty((N, C, L_half), dtype=x.dtype, device=x.device)

        BLOCK_C = 16
        c_blocks = (C + BLOCK_C - 1) // BLOCK_C

        # K_TOK divides L_half and is pow2; keep small (<=32) for the narrow
        # 2x coalescing overlap of this fused stride-2 average.
        K_TOK = 32
        n_tok_blocks = (L_half + K_TOK - 1) // K_TOK

        grid = (n_tok_blocks, c_blocks, N)
        _avgpool_gelu_kernel[grid](
            x, out, N, C, L,
            C * L, L_half, C * L_half,
            K_TOK=K_TOK, BLOCK_C=BLOCK_C,
        )
        return out
