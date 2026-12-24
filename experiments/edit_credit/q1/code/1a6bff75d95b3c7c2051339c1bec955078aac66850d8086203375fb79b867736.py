import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_full(X, Out, C, N, M, shift_n, shift_m,
                   BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    plane = N * M
    tiles_per_plane = tl.cdiv(plane, BLOCK)
    c = pid // tiles_per_plane
    tile = pid % tiles_per_plane
    lin = tile * BLOCK + tl.arange(0, BLOCK)
    mask = lin < plane
    n = lin // M
    m = lin % M
    sn = (n - shift_n) % N
    sm = (m - shift_m) % M
    # X layout: (C, N, M) contiguous (leading dims flattened into C)
    src = c * plane + sn * M + sm
    dst = c * plane + n * M + m
    val = tl.load(X + src, mask=mask, other=0.0)
    tl.store(Out + dst, tl.sin(val), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        out = torch.empty_like(x)
        shape = x.shape
        M = shape[-1]
        N = shape[-2]
        C = 1
        for s in shape[:-2]:
            C *= s
        shift_n, shift_m = self.shift_amount
        BLOCK = 1024
        tiles_per_plane = triton.cdiv(N * M, BLOCK)
        grid = (C * tiles_per_plane,)
        _roll_sin_full[(grid,)](
            x, out, C, N, M, shift_n, shift_m,
            BLOCK=BLOCK,
        )
        return out
