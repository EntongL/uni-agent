import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(X, Out, N, M, shift_n, shift_m,
                     BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    # Total elements in the (N, M) plane
    total = N * M
    # Loop over tiles of the output plane
    for off in range(0, total, BLOCK_N * BLOCK_M):
        idx = off + tl.program_id(0) * 0  # placeholder
        # We actually tile linearly across the whole plane using pid as a stride
        # Use a 2D tile within the plane
        # Linear index within plane
        lin = off + tl.arange(0, BLOCK_N * BLOCK_M)
        mask = lin < total
        n = lin // M
        m = lin % M
        # source index after roll: out[n, m] = x[(n - shift_n) % N, (m - shift_m) % M]
        sn = (n - shift_n) % N
        sm = (m - shift_m) % M
        # X is 4D: (C, N, M) with leading batch dim B
        # We process one batch-plane pair per program? Instead handle full 4D.
        # Here X passed as 3D (B*N, M) flattened? We'll pass full 4D and handle B.
        val = tl.load(X + sn * M + sm, mask=mask, other=0.0)
        tl.store(Out + n * M + m, tl.sin(val), mask=mask)


@triton.jit
def _roll_sin_full(X, Out, B, N, M, shift_n, shift_m,
                   BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles one (b) slice? Use grid over B * tiles
    # Total plane elements
    plane = N * M
    # pid encodes (b, tile)
    tiles_per_plane = tl.cdiv(plane, BLOCK)
    b = pid // tiles_per_plane
    tile = pid % tiles_per_plane
    lin = tile * BLOCK + tl.arange(0, BLOCK)
    mask = lin < plane
    n = lin // M
    m = lin % M
    sn = (n - shift_n) % N
    sm = (m - shift_m) % M
    # X layout: (B, N, M) contiguous
    src = b * plane + sn * M + sm
    dst = b * plane + n * M + m
    val = tl.load(X + src, mask=mask, other=0.0)
    tl.store(Out + dst, tl.sin(val), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        out = torch.empty_like(x)
        B, N, M = x.shape
        shift_n, shift_m = self.shift_amount
        BLOCK = 1024
        tiles_per_plane = triton.cdiv(N * M, BLOCK)
        grid = (B * tiles_per_plane,)
        _roll_sin_full[(grid,)](
            x, out, B, N, M, shift_n, shift_m,
            BLOCK=BLOCK,
        )
        return out
