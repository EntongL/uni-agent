import torch
import triton
import triton.language as tl


@triton.jit
def _unsq_all_1d_kernel(X, Y, N, TILE: tl.constexpr):
    # x is 1D contiguous [N]; dim=1 -> unsqueeze to [N,1] -> all over axis1 (len 1).
    # result[i] = (x[i] != 0), NaN/Inf treated as True (torch.all truthiness).
    base = tl.program_id(0) * TILE
    offs = base + tl.arange(0, TILE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=1.0)
    nz = (x != 0.0) | (x != x) | (x == float("inf")) | (x == float("-inf"))
    tl.store(Y + offs, nz, mask=mask)


@triton.jit
def _unsq_all_2d_kernel(X, Y, M, N, sx, sy, TILE: tl.constexpr):
    # Reduce a contiguous unsqueezed view along its unit axis:
    # xu[m, n] = X[m*sx + n]; out[m] = all_n(xu[m, n]).
    m = tl.program_id(0) * TILE + tl.arange(0, TILE)
    mm = m < M
    n = tl.arange(0, 32)
    nm = n < N
    vals = tl.load(X + m[:, None] * sx + n[None, :], mask=mm[:, None] & nm[None, :], other=1.0)
    nz = (vals != 0.0) | (vals != vals) | (vals == float("inf")) | (vals == float("-inf"))
    res = tl.min(tl.sum(nz.to(tl.int32), axis=1), axis=0)
    tl.store(Y + m * sy, res.to(tl.int1) & 1, mask=mm)


def _launch(x: torch.Tensor, dim: int, device) -> torch.Tensor:
    xu = torch.unsqueeze(x, dim)
    N = xu.size(dim)
    if N != 1:
        raise RuntimeError("episode expects a length-1 unsqueezed reduction axis")
    x_c = xu.contiguous()
    out_shape = list(x_c.shape)
    del out_shape[dim]
    out = torch.empty(tuple(out_shape), device=device, dtype=torch.bool)
    if x_c.numel() == 0:
        return out
    if x_c.dim() == 1:
        n = x_c.numel()
        TILE = 256
        grid = (triton.cdiv(n, TILE),)
        _unsq_all_1d_kernel[grid](x_c, out, n, TILE)
        return out
    M = x_c.numel()
    sx = 1
    sy = 1
    TILE = 256
    grid = (triton.cdiv(M, TILE),)
    _unsq_all_2d_kernel[grid](x_c, out, M, 1, sx, sy, TILE)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _launch(x, self.dim, x.device)
