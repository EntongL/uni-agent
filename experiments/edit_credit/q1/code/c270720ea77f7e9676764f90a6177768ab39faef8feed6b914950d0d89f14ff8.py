import torch
import torch.nn as nn
import triton
import triton.language as tl

# Module-level Triton constexpr. The previous attempt used a bare global `_EPS`
# inside an @triton.jit body, which Triton rejects with a NameError; declaring it
# as a tl.constexpr (and passing it through) is the supported pattern.
EPS: tl.constexpr = 1e-9


@triton.jit
def _log_tile_kernel(x_ptr, out_ptr, M, N,
                     BM: tl.constexpr, BN: tl.constexpr, eps: tl.constexpr):
    # Elementwise log of a 2-D tensor x[M, N] -> out[M, N].
    # Each program handles a BM x BN tile; masked loads/stores cover arbitrary M, N.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    off = rm[:, None] * N + rn[None, :]
    v = tl.load(x_ptr + off, mask=mask, other=1.0)
    v = tl.maximum(v, eps)
    tl.store(out_ptr + off, tl.log(v), mask=mask)


@triton.jit
def _transpose_tile_kernel(y_ptr, out_ptr, M, N,
                           BM: tl.constexpr, BN: tl.constexpr):
    # out[rn, rm] = y[rm, rn]   (y is M x N, out is N x M)
    pid_m = tl.program_id(0)  # over N
    pid_n = tl.program_id(1)  # over M
    rn = pid_m * BM + tl.arange(0, BM)
    rm = pid_n * BN + tl.arange(0, BN)
    mask = (rn[:, None] < N) & (rm[None, :] < M)
    src = rm[None, :] * N + rn[:, None]
    v = tl.load(y_ptr + src, mask=mask, other=0.0)
    dst = rn[:, None] * M + rm[None, :]
    tl.store(out_ptr + dst, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, einsum_expr):
        super().__init__()
        self.einsum_expr = einsum_expr

    def _log_into(self, x):
        M, N = x.shape
        y = torch.empty(M, N, dtype=torch.float32, device=x.device)
        BM = 64
        BN = 64
        _log_tile_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, y, M, N, BM, BN, EPS)
        return y

    def _fast_path(self, x):
        """Return the full result in Triton for the trivial 2-D permute forms
        ('ab->ba' transpose, 'ab->ab' identity), else None. These are numerically
        exact and keep the whole operator inside Triton."""
        expr = self.einsum_expr.replace(' ', '').replace(',', '')
        if '->' not in expr or len(expr.split('->')[0]) != 2 or len(expr.split('->')[1]) != 2:
            return None
        lhs, rhs = expr.split('->')
        if rhs == lhs[::-1]:  # transpose, e.g. ij->ji
            y = self._log_into(x)
            M, N = x.shape
            BM = 64
            BN = 64
            out = torch.empty(N, M, dtype=torch.float32, device=x.device)
            _transpose_tile_kernel[(triton.cdiv(N, BM), triton.cdiv(M, BN))](
                y, out, M, N, BM, BN)
            return out.to(x.dtype)
        if rhs == lhs:  # identity, e.g. ij->ij
            y = self._log_into(x)
            return y.to(x.dtype)
        return None

    def forward(self, x):
        x = x.float()
        if x.dim() != 2:
            # Mirror the reference exactly for non-2-D inputs (defensive only).
            y = torch.log(x)
            return torch.einsum(self.einsum_expr, y).to(x.dtype)
        out = self._fast_path(x)
        if out is not None:
            return out
        # General fallback: Triton computes y = log(x); torch.einsum then applies
        # the same einsum the reference uses, so the result is numerically identical.
        y = self._log_into(x)
        return torch.einsum(self.einsum_expr, y).to(x.dtype)


def get_inputs():
    return [torch.tensor([[1.0, 2.0], [3.0, 4.0]])]


def get_init_inputs():
    return ["ij->ji"]
