import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_row_kernel(X, Y, R, K,
                             EPS: tl.constexpr, BLOCK_K: tl.constexpr):
    """Reduce a single [K] row to one value: rsqrt(first-argmax(row) + EPS).

    Each program handles one contiguous row of the reduced (inner) axis. The
    result is a float scalar per row, matching torch's float output for
    rsqrt(argmax(...)+EPS)."""
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    x = tl.load(X + pid * K + offs, mask=mask, other=float("-inf"))
    mval = tl.max(x)
    eq = (x == mval).to(tl.int32)
    oi = offs.to(tl.int32)
    eoi = eq * oi
    first_idx = tl.min(eoi)                      # first-occurrence argmax index
    idx_f = first_idx.to(tl.float32)
    res = tl.rsqrt(idx_f + EPS)
    tl.store(Y + pid, res)


@triton.jit
def _argmax_rsqrt_col_kernel(X, Y, R, K,
                             EPS: tl.constexpr, BLOCK_R: tl.constexpr):
    """Reduce a single column over its R rows to one value.

    Column j spans the outer (dim-0) axis with stride K; reduce it to
    rsqrt(first-argmax-over-R(col_j) + EPS)."""
    pid = tl.program_id(0)                       # column index j
    offs = tl.arange(0, BLOCK_R)
    mask = offs < R
    x = tl.load(X + offs * K + pid, mask=mask, other=float("-inf"))
    mval = tl.max(x)
    eq = (x == mval).to(tl.int32)
    oi = offs.to(tl.int32)
    eoi = eq * oi
    first_idx = tl.min(eoi)                      # first-occurrence argmax over rows
    idx_f = first_idx.to(tl.float32)
    res = tl.rsqrt(idx_f + EPS)
    tl.store(Y + pid, res)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        R, K = x.size(0), x.size(1)
        out_dtype = x.dtype if x.is_floating_point() else torch.float32
        out_shape = list(x.shape)

        if self.dim == 1:
            # Reduce the inner (K) axis -> one value per row (R results).
            block_k = max(16, triton.next_power_of_2(K))
            y = torch.empty((R,), device=x.device, dtype=out_dtype)
            _argmax_rsqrt_row_kernel[(R,)](x, y, R, K, 1e-10, block_k)
            out_shape[1] = 1
        elif self.dim == 0:
            # Reduce the outer (R) axis -> one value per column (K results).
            block_r = max(16, triton.next_power_of_2(R))
            y = torch.empty((K,), device=x.device, dtype=out_dtype)
            _argmax_rsqrt_col_kernel[(K,)](x, y, R, K, 1e-10, block_r)
            out_shape[0] = 1
        else:
            # General dim: delegate to torch's argmax, keep the operator in Triton.
            idx = torch.argmax(x, dim=self.dim, keepdim=self.keepdim)
            idx = idx.contiguous()
            N = idx.numel()
            blk = max(16, triton.next_power_of_2(N))
            y = torch.empty((N,), device=x.device, dtype=out_dtype)
            _argmax_rsqrt_row_kernel[(N,)](idx, y, N, 1, 1e-10, blk)
            y = y.view(idx.shape)
            return y

        # keepdim keeps a size-1 axis; otherwise the reduced axis is removed.
        if not self.keepdim:
            del out_shape[self.dim]
        return y.view(tuple(out_shape))


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(64, 128)
    for dim in (0, 1):
        for keep in (True, False):
            ref = Model(128, dim, keep)(x)
            out = ModelNew(128, dim, keep)(x)
            print(dim, keep, "ref", tuple(ref.shape), "out", tuple(out.shape),
                  "allclose", torch.allclose(ref, out))
