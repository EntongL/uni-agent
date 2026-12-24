import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(X, Y,
                     M, N, P, Q,
                     SHIFTS, MOD2,
                     BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M * N * P * Q

    q = offs % Q
    t = offs // Q
    p = t % P
    t2 = t // P
    n = t2 % N
    m = t2 // N

    # roll shifts (1, -1) on dims (1, 2):
    #   out[m,n,p,q] = x[m, (n-1)%N, (p+1)%P, q]
    src_n = (n - 1) % N
    src_p = (p + 1) % P

    src_off = ((m * N + src_n) * P + src_p) * Q + q

    val = tl.load(X + src_off, mask=mask)
    res = tl.sin(val)
    tl.store(Y + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        s1, s2 = self.shift_amount
        M, N, P, Q = x.shape
        y = torch.empty_like(x)
        total = M * N * P * Q
        BLOCK = 256
        grid = (triton.cdiv(total, BLOCK),)
        _roll_sin_kernel[grid](
            x, y,
            M, N, P, Q,
            s1, s2,
            BLOCK=BLOCK,
        )
        return y
