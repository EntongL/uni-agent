import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(X, Out, TOTAL, N, M, K, shift_n, shift_m,
                     BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lin = pid * BLOCK + tl.arange(0, BLOCK)
    mask = lin < TOTAL
    # decompose linear index into (b, n, m, k) for shape (B, N, M, K)
    k = lin % K
    mk = lin // K
    m = mk % M
    nm = mk // M
    n = nm % N
    # b = nm // N  (not needed for indexing since we use linear src)
    sn = (n - shift_n) % N
    sm = (m - shift_m) % M
    # source linear index: same b, sn, sm, k
    # b = nm // N
    b = nm // N
    src = ((b * N + sn) * M + sm) * K + k
    val = tl.load(X + src, mask=mask, other=0.0)
    tl.store(Out + lin, tl.sin(val), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        out = torch.empty_like(x)
        B, N, M, K = x.shape
        TOTAL = B * N * M * K
        shift_n, shift_m = self.shift_amount
        BLOCK = 1024
        grid = (triton.cdiv(TOTAL, BLOCK),)
        _roll_sin_kernel[grid](
            x, out, TOTAL, N, M, K, shift_n, shift_m,
            BLOCK=BLOCK,
        )
        return out
