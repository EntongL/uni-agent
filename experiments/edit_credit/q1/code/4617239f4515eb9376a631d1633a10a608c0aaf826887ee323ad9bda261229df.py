import torch
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(X, Y, M, N,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    b = tl.program_id(0)
    rm = tl.arange(0, BLOCK_M)
    rn = tl.arange(0, BLOCK_N)
    rmask = rm < M
    nmask = rn < N
    for m0 in range(0, M, BLOCK_M):
        row = m0 + rm
        off = b * M * N + row[:, None] * N + rn[None, :]
        mask = rmask[:, None] & nmask[None, :]
        x = tl.load(X + off, mask=mask)
        sign = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
        keep = mask & (row[:, None] >= rn[None, :])
        out = tl.where(keep, sign, 0.0)
        tl.store(Y + off, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        B, M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 16
        if M > BLOCK_M:
            BLOCK_M = triton.next_power_of_2(M)
        if N > BLOCK_N:
            BLOCK_N = triton.next_power_of_2(N)
        grid = (B,)
        _tril_sign_kernel[grid](x, out, M, N,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
