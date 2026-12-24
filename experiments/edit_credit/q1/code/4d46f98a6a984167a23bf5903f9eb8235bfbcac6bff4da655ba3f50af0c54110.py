import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT,
                     R, S, C,
                     BLOCK_RS: tl.constexpr,
                     C_PER: tl.constexpr):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    pid2 = tl.program_id(2)

    # output element: row = pid0, col = pid1, c_base = pid2 * C_PER
    c_base = pid2 * C_PER
    x_ptr = X + pid0 * S * C + pid1 * C + c_base
    out_ptr = OUT + (pid0 * R + pid1) * C_PER

    c_off = tl.arange(0, C_PER)
    rs_off = tl.arange(0, BLOCK_RS)
    mask = (rs_off < R)[:, None] & (c_off < C)[None, :]

    # base address for a given channel: [BLOCK_RS, C_PER]
    base = x_ptr + c_off[None, :] + rs_off[:, None] * (S * C)

    m = tl.full((BLOCK_RS, C_PER), float("-inf"), tl.float32)
    for c in range(0, C, C_PER):
        x = tl.load(base + c, mask=mask, other=float("-inf"))
        m = tl.maximum(m, x)

    r = tl.log2(m)
    tl.store(out_ptr + c_off[None, :], r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        R, S, C, D = x.shape
        x = x.contiguous()
        out = torch.empty((R, S, 1, D), device=x.device, dtype=x.dtype)

        C_PER = 64
        if C % C_PER != 0:
            C_PER = 32
        if C % C_PER != 0:
            C_PER = 16
        if C % C_PER != 0:
            C_PER = 8
        if C % C_PER != 0:
            C_PER = 4
        if C % C_PER != 0:
            C_PER = 2
        if C % C_PER != 0:
            C_PER = 1

        BLOCK_RS = 32
        while R % BLOCK_RS != 0:
            BLOCK_RS //= 2
        if BLOCK_RS < 1:
            BLOCK_RS = 1

        grid = (R // BLOCK_RS, S, D // C_PER)
        _max_log2_kernel[grid](x, out, R, S, C,
                               BLOCK_RS=BLOCK_RS, C_PER=C_PER)
        return out
