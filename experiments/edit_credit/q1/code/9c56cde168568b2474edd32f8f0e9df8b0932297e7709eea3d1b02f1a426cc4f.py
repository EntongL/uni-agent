import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_2d(X, Y, N, X0, X1, Y0, Y1,
               BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr):
    """out[y0][y1] = sum_b X[b][x0][x1];  X contiguous (N, X0, X1)."""
    ox0 = tl.arange(0, BLOCK_X)
    ox1 = tl.arange(0, BLOCK_Y)
    acc = tl.zeros((BLOCK_X, BLOCK_Y), dtype=X.dtype.element_ty)
    for b in tl.range(0, N):
        xb = tl.load(X + (b * X0 + ox0[:, None]) * X1 + ox1[None, :])
        acc += xb
    off = ox0[:, None] * Y1 + ox1[None, :]
    tl.store(Y + off, acc)


@triton.jit
def _einsum_3d(X, Y, N, X0, X1, X2, Y0, Y1, Y2,
               BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr, BLOCK_Z: tl.constexpr):
    """out[y0][y1][y2] = sum_b X[b][x0][x1][x2];  X contiguous (N, X0, X1, X2)."""
    ox0 = tl.arange(0, BLOCK_X)
    ox1 = tl.arange(0, BLOCK_Y)
    ox2 = tl.arange(0, BLOCK_Z)
    acc = tl.zeros((BLOCK_X, BLOCK_Y, BLOCK_Z), dtype=X.dtype.element_ty)
    for b in tl.range(0, N):
        xb = tl.load(X + (b * X0 + ox0[:, None, None]) * (X1 * X2)
                     + ox1[None, :, None] * X2 + ox2[None, None, :])
        acc += xb
    off = ox0[:, None, None] * (Y1 * Y2) + ox1[None, :, None] * Y2 + ox2[None, None, :]
    tl.store(Y + off, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_expr):
        super().__init__()
        self.einsum_expr = einsum_expr

    def forward(self, x):
        xl = torch.log(x)
        expr = self.einsum_expr
        r = xl.ndim
        op = torch.einsum_path(expr, xl, optimize=True)[0]
        assert isinstance(op, tuple) and op[0] == "elementwise", f"unsupported einsum {op!r}"
        batch_shape, x_idx, y_idx = op[1]
        x_idx = list(x_idx)
        y_idx = list(y_idx)
        batch_shape = [int(b) for b in batch_shape]
        N = int(torch.tensor(batch_shape).prod()) if batch_shape else 1

        if r == 2:
            X0, X1 = int(x_idx[0]), int(x_idx[1])
            Y0, Y1 = int(y_idx[0]), int(y_idx[1])
            xperm = xl.permute(*x_idx).contiguous()
            xb = xperm.reshape(N, X0, X1)
            out = torch.empty((Y0, Y1), device=xl.device, dtype=xl.dtype)
            _einsum_2d[(1,)](xb, out, N, X0, X1, Y0, Y1,
                             BLOCK_X=triton.next_power_of_2(X0),
                             BLOCK_Y=triton.next_power_of_2(X1))
            return out
        if r == 3:
            X0, X1, X2 = int(x_idx[0]), int(x_idx[1]), int(x_idx[2])
            Y0, Y1, Y2 = int(y_idx[0]), int(y_idx[1]), int(y_idx[2])
            xperm = xl.permute(*x_idx).contiguous()
            xb = xperm.reshape(N, X0, X1, X2)
            out = torch.empty((Y0, Y1, Y2), device=xl.device, dtype=xl.dtype)
            _einsum_3d[(1,)](xb, out, N, X0, X1, X2, Y0, Y1, Y2,
                             BLOCK_X=triton.next_power_of_2(X0),
                             BLOCK_Y=triton.next_power_of_2(X1),
                             BLOCK_Z=triton.next_power_of_2(X2))
            return out
        raise ValueError(f"unsupported rank {r} for {expr}")
