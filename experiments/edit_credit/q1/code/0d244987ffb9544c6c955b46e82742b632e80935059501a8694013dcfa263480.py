import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, y_ptr,
                     R, C, S, D,
                     R_PER, S_PER, D_PER,
                     SD0,
                     BLOCK_C: tl.constexpr,
                     BLOCK_R: tl.constexpr,
                     BLOCK_SD: tl.constexpr):
    pid = tl.program_id(0)

    r0 = pid // (S_PER * D_PER)
    rem = pid % (S_PER * D_PER)
    s0 = (rem // D_PER) * S
    d0 = (rem % D_PER) * D
    SD0 = SD0 + s0 * D + d0

    offs_sd = tl.arange(0, BLOCK_SD)
    sd = offs_sd // D + (offs_sd % D) * D   # (s,d) offsets within this tile
    offs_c = tl.arange(0, BLOCK_C)
    offs_r = tl.arange(0, BLOCK_R)

    for rb in range(0, R, BLOCK_R):
        r = r0 + rb + offs_r
        mr = r < R
        r2 = tl.where(mr, r, 0)

        # dense contiguous slab gather over c
        # x[r, c, s, d] -> r*C*S*D + c*S*D + s*D + d
        x = tl.load(x_ptr + (r2 * C * S * D)[:, None]
                    + offs_c[None, :] * S * D
                    + (SD0 + sd)[None, :],
                    mask=mr[:, None] & (offs_c[None, :] < C),
                    other=float("-inf"))
        m = tl.max(x, axis=1)              # [BLOCK_R, BLOCK_SD]
        y = tl.log2(m)

        # y[r, 0, s, d] -> r*S*D + s*D + d
        tl.store(y_ptr + (r * S * D)[:, None]
                 + (SD0 + sd)[None, :],
                 y, mask=mr[:, None])


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        R, C, S, D = x.shape
        out = torch.empty((R, 1, S, D), dtype=x.dtype, device=x.device)
        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_R = triton.next_power_of_2(R)
        # dense (s,d) tiles per program; small enough to keep total programs <= 65535
        S_PER = 1
        D_PER = 8
        n_s = S // S_PER
        n_d = D // D_PER
        R_PER = (R + n_s * n_d - 1) // (n_s * n_d)
        n_prog = R_PER * n_s * n_d
        _max_log2_kernel[(n_prog,)](x, out, R, C, S, D,
                                    R_PER, S_PER, D_PER, 0,
                                    BLOCK_C=BLOCK_C,
                                    BLOCK_R=BLOCK_R,
                                    BLOCK_SD=S_PER * D_PER)
        return out
