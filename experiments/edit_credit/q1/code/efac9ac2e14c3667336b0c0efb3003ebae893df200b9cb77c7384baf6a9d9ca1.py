import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Out,
                     S, D, C,
                     BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_sd = tl.program_id(1)
    row0 = pid_sd * BLOCK_S
    offs_s = row0 + tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, BLOCK_D)
    s_mask = offs_s < S
    d_mask = offs_d < D
    mask = s_mask[:, None] & d_mask[None, :]

    # X: [B, C, S, D]; element (b, c, s, d) at ((b*C + c)*S + s)*D + d
    # Fix b and tile over (s, d); reduce over c.
    xbase = (pid_b * C * S + offs_s) * D + offs_d  # [S, D]
    xbase = xbase[None, :, :]                      # [1, S, D]
    offs_c = tl.arange(0, C)[:, None, None]        # [C, 1, 1]
    ptr = X + (offs_c * S * D) + xbase             # [C, S, D]
    acc = tl.full([BLOCK_S, BLOCK_D], float("-inf"), dtype=tl.float32)
    for _ in range(C):
        v = tl.load(ptr, mask=mask[None, :, :], other=float("-inf"))
        acc = tl.maximum(acc, v)
        ptr += S * D

    res = tl.math.log2(acc)

    # Out: [B, 1, S, D]; element (b, 0, s, d) at (b*S + s)*D + d
    obase = (pid_b * S + offs_s) * D + tl.arange(0, BLOCK_D)  # [S, D]
    optr = Out + obase
    tl.store(optr, res, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, S, D = x.shape
        out = torch.empty((B, 1, S, D), device=x.device, dtype=x.dtype)
        BLOCK_S = _next_pow2(S)
        BLOCK_D = _next_pow2(D)
        grid = (B, triton.cdiv(S, BLOCK_S))
        _max_log2_kernel[grid](x, out, S, D, C,
                               BLOCK_S=BLOCK_S, BLOCK_D=BLOCK_D)
        return out
