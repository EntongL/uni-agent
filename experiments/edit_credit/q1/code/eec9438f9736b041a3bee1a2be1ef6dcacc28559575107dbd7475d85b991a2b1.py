import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_full(X, Out, B, N, M, K, shift_n, shift_m,
                   BLOCK: tl.constexpr):
    # X shape: (B, N, M, K) contiguous
    # roll on dims (1, 2) i.e. N and M
    # out[b, n, m, k] = sin(x[b, (n-shift_n)%N, (m-shift_m)%M, k])
    pid = tl.program_id(0)
    # plane = N * M * K elements per b
    plane = N * M * K
    tiles_per_plane = tl.cdiv(plane, BLOCK)
    b = pid // tiles_per_plane
    tile = pid % tiles_per_plane
    lin = tile * BLOCK + tl.arange(0, BLOCK)
    mask = lin < plane
    # decompose lin into (n, m, k)
    k = lin % K
    nm = lin // K
    m = nm % M
    n = nm // M
    sn = (n - shift_n) % N
    sm = (m - shift_m) % M
    src = b * plane + sn * M * K + sm * K + k
    dst = b * plane + n * M * K + m * K + k
    val = tl.load(X + src, mask=mask, other=0.0)
    tl.store(Out + dst, tl.sin(val), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        out = torch.empty_like(x)
        B, N, M, K = x.shape
        shift_n, shift_m = self.shift_amount
        BLOCK = 1024
        plane = N * M * K
        tiles_per_plane = triton.cdiv(plane, BLOCK)
        grid = (B * tiles_per_plane,)
        _roll_sin_full[grid](
            x, out, B, N, M, K, shift_n, shift_m,
            BLOCK=BLOCK,
        )
        return out
