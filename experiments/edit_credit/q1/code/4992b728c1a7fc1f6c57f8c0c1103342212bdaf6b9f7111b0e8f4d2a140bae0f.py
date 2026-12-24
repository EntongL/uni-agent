import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr, CHUNK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # Load the row once.  For the unmasked (N == BLOCK_SIZE) case every element is
    # real, so the `other` value is never used and no inf/-inf/NaN comparison ever
    # occurs.  A finite fallback is kept for generality.
    x = tl.load(base + offs, mask=mask, other=1.0)

    # Stable 0-based rank of x[i] = # {j : x[j] < x[i]}.  For a continuous
    # (tie-free) row this equals the ascending sort position, so the two central
    # ranks (N//2 - 1 and N//2) hold exactly the two middle order statistics.
    # Pairwise comparisons are chunked to keep the intermediate matrix small.
    less = tl.zeros((BLOCK_SIZE,), dtype=x.dtype)
    for c in range(0, BLOCK_SIZE, CHUNK):
        co = c + tl.arange(0, CHUNK)
        cmask = co < N
        xc = tl.load(base + co, mask=cmask, other=1.0)
        cmp_less = (x[:, None] > xc[None, :]).to(x.dtype)
        less += tl.sum(cmp_less, 1)

    half = N // 2
    lo = tl.sum(tl.where((less == (half - 1)) & mask, x, 0.0), 0)
    hi = tl.sum(tl.where((less == half) & mask, x, 0.0), 0)
    med = (lo + hi) * 0.5
    tl.store(Y + row, tl.math.tanh(med))


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        batch, N = x.shape
        # Match the reference output shape exactly: torch.median(x, dim=1)[0] has
        # shape (batch, 1), so the kernel writes one value per row into a
        # (batch, 1) tensor and we return it (2-D), not a squeezed 1-D vector.
        y = torch.empty((batch, 1), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        CHUNK = 32
        _median_tanh_kernel[(batch,)](x, y, N, BLOCK_SIZE=BLOCK_SIZE, CHUNK=CHUNK)
        return y
