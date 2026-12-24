import torch
import triton
import triton.language as tl


@triton.jit
def _cudallm_roll_sin_v4(X, Out, B, N, M, K, shift_n, shift_m,
                         BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = tl.num_programs(0)
    plane = M * K
    bn_plane = N * plane
    total_elems = B * bn_plane
    for base in range(pid * BLOCK, total_elems, total * BLOCK):
        lin = base + tl.arange(0, BLOCK)
        mask = lin < total_elems
        b = lin // bn_plane
        rem = lin % bn_plane
        n = rem // plane
        rem2 = rem % plane
        m = rem2 // K
        k = rem2 % K
        sn = (n - shift_n) % N
        sm = (m - shift_m) % M
        src = (b * N + sn) * plane + sm * K + k
        val = tl.load(X + src, mask=mask, other=0.0)
        tl.store(Out + lin, tl.sin(val), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        out = torch.empty_like(x)
        B, N, M, K = x.shape
        shift_n, shift_m = self.shift_amount
        BLOCK = 4096
        grid = (256,)
        _cudallm_roll_sin_v4[grid](
            x, out, B, N, M, K, shift_n, shift_m,
            BLOCK=BLOCK,
        )
        return out
