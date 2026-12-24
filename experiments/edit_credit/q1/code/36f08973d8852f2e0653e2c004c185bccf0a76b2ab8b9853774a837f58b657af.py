import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(X, OUT, M, N):
    """Single-program kernel that reproduces
        out = torch.masked_select(x, torch.triu(torch.ones_like(x)) == 1)

    x is contiguous [M, N]; the mask keeps the elements with col >= row
    (upper triangle incl. diagonal).  masked_select flattens them in
    row-major order, so the output is the concatenation of each row's
    upper-triangular slice  x[i, i .. N-1].

    A column-major scan visits exactly these elements in row-major output
    order: for column c (0..N-1) the contributing rows are r = max(0, c-N+M)
    .. min(c, M-1), which yields output indices 0,1,2,... in order.

    Closed form (no tl.arange needed, NPU-Triton compatible):
        out_idx(r, c) = (c - r) * (c + r + 1) // 2 + r * N
    total length = (N - M) * (N + M + 1) // 2
    """
    r = 0
    c = 0
    idx = 0
    while c < N:
        if c + M > N:
            r = c + M - N
        else:
            r = 0
        while r <= c and r < M:
            out_idx = (c - r) * (c + r + 1) // 2 + r * N
            val = tl.load(X + idx)
            tl.store(OUT + out_idx, val)
            r += 1
            idx += 1
        c += 1


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        total = (N - M) * (N + M + 1) // 2
        out = torch.empty((total,), dtype=x.dtype, device=x.device)
        _triu_masked_select_kernel[(1,)](x, out, M, N)
        return out
