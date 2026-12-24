import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(X, Y, K, M, D,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    offs = rm[:, None] * M + rn[None, :]
    mask = (rm[:, None] < K) & (rn[None, :] < M)
    triu_mask = (rn[None, :] - rm[:, None]) >= D

    val = tl.load(X + offs, mask=mask & triu_mask, other=0.0)

    # IEEE-754 fmod(v, 3.0) (sign of v), then shift to [0,3) to match
    # torch.remainder (sign of divisor 3.0 > 0).
    f = tl.inline_asm_elementwise(
        asm="fmodf $0, $1, 3.0;",
        constraints="=r,r",
        args=[val],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    rem = tl.where(f < 0, f + 3.0, f)

    tl.store(Y + offs, rem, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal

    def forward(self, x):
        x = x.contiguous()
        K, M = x.shape
        out = torch.empty_like(x)

        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(K, BLOCK_M), triton.cdiv(M, BLOCK_N))
        _triu_remainder_kernel[grid](
            x, out, K, M, self.diagonal,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
