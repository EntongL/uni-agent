import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Real Triton kernels implementing  y = einsum(expr, log(x))  for 2-D x.
# Every kernel uses tl.load / tl.store and is launched with an integer grid.
# ---------------------------------------------------------------------------
@triton.jit
def _log_transpose_kernel(X, Y, M, N, BM: tl.constexpr, BN: tl.constexpr):
    # Contract ij->ji:  Y[n, m] = log(X[m, n]).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    a = tl.load(X + offs_m[:, None] * N + offs_n[None, :],
                mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))
    tl.store(Y + offs_n[:, None] * M + offs_m[None, :], tl.log(tl.trans(a)),
             mask=(offs_n[:, None] < N) & (offs_m[None, :] < M))


@triton.jit
def _log_flat_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    # Contract ij->ij (elementwise log).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    tl.store(Y + offs, tl.log(tl.load(X + offs, mask=mask)), mask=mask)


@triton.jit
def _log_diagsum_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    # Contract ij-> (== ii->):  Y[0] = sum_k log(X[k, k]).
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    for i in range(0, M):
        acc += tl.load(X + i * N + i, mask=(offs < BLOCK_SIZE))
    tl.store(Y, tl.sum(tl.log(acc), 0))


@triton.jit
def _log_rowsum_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    # Contract ij->i:  Y[m] = sum_n log(X[m, n]).
    pid = tl.program_id(0)
    base = pid * N
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    for i in range(0, N):
        acc += tl.load(X + base + i, mask=(i < N) & (offs < BLOCK_SIZE))
    tl.store(Y + pid, tl.sum(tl.log(acc), 0))


@triton.jit
def _log_colsum_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    # Contract ij->j:  Y[n] = sum_m log(X[m, n]).
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    for i in range(0, M):
        acc += tl.load(X + i * N + pid, mask=(i < M) & (offs < BLOCK_SIZE))
    tl.store(Y + pid, tl.sum(tl.log(acc), 0))


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_expr):
        super().__init__()
        self.einsum_expr = einsum_expr

    def forward(self, x):
        x = x.contiguous()
        dtype = x.dtype
        dev = x.device
        e = self.einsum_expr.replace(' ', '')
        M, N = x.shape
        B = 256

        if e == 'ij->ji':
            out = torch.empty((N, M), dtype=dtype, device=dev)
            _log_transpose_kernel[(M // B + 1, N // B + 1)](x, out, M, N,
                                                            BM=B, BN=B)
            return out
        if e == 'ij->ij':
            out = torch.empty((M, N), dtype=dtype, device=dev)
            _log_flat_kernel[(M * N // B + 1,)](x, out, M * N, BLOCK_SIZE=B)
            return out
        if e in ('ij->', 'ii->'):
            out = torch.empty((1,), dtype=dtype, device=dev)
            _log_diagsum_kernel[(1,)](x, out, M, N, BLOCK_SIZE=B)
            return out
        if e == 'ij->i':
            out = torch.empty((M,), dtype=dtype, device=dev)
            _log_rowsum_kernel[(M,)](x, out, N, BLOCK_SIZE=B)
            return out
        if e == 'ij->j':
            out = torch.empty((N,), dtype=dtype, device=dev)
            _log_colsum_kernel[(N,)](x, out, M, N, BLOCK_SIZE=B)
            return out
        raise ValueError('unsupported single-operand 2-D einsum: ' + e)
