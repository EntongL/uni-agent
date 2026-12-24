import torch
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(X, Y,
                      B, M, N,
                      NUM_PROGS,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid0 = tl.program_id(0)
    for m0 in range(pid0, M, NUM_PROGS):
        rm = m0 + tl.arange(0, BLOCK_M)
        rn = tl.arange(0, BLOCK_N)
        mask = (rm[:, None] < M) & (rn[None, :] < N)
        for b in range(0, B):
            off = b * M * N + rm[:, None] * N + rn[None, :]
            x = tl.load(X + off, mask=mask, other=0.0)
            sign = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
            keep = mask & (rm[:, None] >= rn[None, :])
            out = tl.where(keep, sign, 0.0)
            tl.store(Y + off, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        B, M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 128
        BLOCK_N = 128
        if M > BLOCK_M:
            BLOCK_M = triton.next_power_of_2(M)
        if N > BLOCK_N:
            BLOCK_N = triton.next_power_of_2(N)
        NUM_PROGS = min(M, 256)
        _tril_sign_kernel[(NUM_PROGS,)](x, out, B, M, N, NUM_PROGS,
                                        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
