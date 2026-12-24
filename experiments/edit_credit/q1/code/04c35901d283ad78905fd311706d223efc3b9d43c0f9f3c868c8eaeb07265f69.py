import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(X, Out, N, M, K, shift_n, shift_m,
                     BM: tl.constexpr, BK: tl.constexpr):
    b = tl.program_id(0)
    pid = tl.program_id(1)
    num_m = M // BM
    n = pid // num_m
    m_block = pid % num_m
    sn = (n - shift_n) % N
    m = m_block * BM + tl.arange(0, BM)
    sm = (m - shift_m) % M
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        src = (b * N + sn) * M * K + sm[:, None] * K + k[None, :]
        dst = (b * N + n) * M * K + m[:, None] * K + k[None, :]
        val = tl.load(X + src)
        tl.store(Out + dst, tl.sin(val))


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        out = torch.empty_like(x)
        B, N, M, K = x.shape
        shift_n, shift_m = self.shift_amount
        BM = 32
        BK = 64
        grid = (B, N * (M // BM))
        _roll_sin_kernel[grid](
            x, out, N, M, K, shift_n, shift_m,
            BM=BM, BK=BK,
        )
        return out
