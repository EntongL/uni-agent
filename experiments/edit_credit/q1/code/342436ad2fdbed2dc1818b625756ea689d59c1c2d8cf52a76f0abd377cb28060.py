import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Out,
                     B, C, S, D,
                     BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_d = tl.program_id(2)
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)   # [Sb]
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)   # [Db]
    s_mask = offs_s < S
    d_mask = offs_d < D
    mask = s_mask[:, None] & d_mask[None, :]

    s2 = offs_s[:, None]                       # [Sb, 1]
    d2 = offs_d[None, :]                       # [1, Db]
    base = (pid_b * C * S + s2) * D + d2       # [Sb, Db]
    ptr = X + base
    acc = tl.full([BLOCK_S, BLOCK_D], float("-inf"), dtype=tl.float32)
    for _ in range(C):
        v = tl.load(ptr, mask=mask, other=float("-inf"))
        acc = tl.maximum(acc, v)
        ptr += S * D

    res = tl.math.log2(acc)

    obase = (pid_b * S + s2) * D + d2
    tl.store(Out + obase, res, mask=mask)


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
        BLOCK_S = min(_next_pow2(S), 64)
        BLOCK_D = min(_next_pow2(D), 32)
        grid = (B, triton.cdiv(S, BLOCK_S), triton.cdiv(D, BLOCK_D))
        _max_log2_kernel[grid](x, out, B, C, S, D,
                               BLOCK_S=BLOCK_S, BLOCK_D=BLOCK_D)
        return out
