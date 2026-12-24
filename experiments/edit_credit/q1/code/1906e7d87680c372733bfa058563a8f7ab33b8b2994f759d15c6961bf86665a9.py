import torch
import triton
import triton.language as tl


@triton.jit
def _sum_dim0_kernel(x_ptr, out_ptr,
                     M, N,
                     BLOCK_M: tl.constexpr,
                     BLOCK_N: tl.constexpr):
    # Each program reduces a tile of (M rows) x (BLOCK_N cols).
    # Accumulate along the reduction (M) axis in a loop; no atomics needed.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = tl.arange(0, BLOCK_N) < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for i in tl.range(0, M, BLOCK_M):
        m_off = i + tl.arange(0, BLOCK_M)
        offs = m_off[:, None] * N + rn[None, :]
        m_mask = (m_off[:, None] < M) & (rn[None, :] < N)
        v = tl.load(x_ptr + offs, mask=m_mask, other=0.0)
        acc += v

    # Collapse the (BLOCK_M) reduction axis into one row of BLOCK_N values.
    res = tl.sum(acc, axis=0)
    out_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    tl.store(out_ptr + out_off, res, mask=n_mask)


@triton.jit
def _sum_dim1_kernel(x_ptr, out_ptr,
                     M, N,
                     BLOCK_M: tl.constexpr,
                     BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = tl.arange(0, BLOCK_M) < M
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for i in tl.range(0, N, BLOCK_N):
        n_off = i + tl.arange(0, BLOCK_N)
        offs = rm[:, None] * N + n_off[None, :]
        nmask = (rm[:, None] < M) & (n_off[None, :] < N)
        v = tl.load(x_ptr + offs, mask=nmask, other=0.0)
        acc += v
    res = tl.sum(acc, axis=1)
    out_off = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    tl.store(out_ptr + out_off, res, mask=m_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim
        self.input_shape = tuple(input_shape)

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        if self.dim == 0:
            out = torch.empty((N,), device=x.device, dtype=x.dtype)
            BLOCK_N = 128
            BLOCK_M = 16
            grid = (1, triton.cdiv(N, BLOCK_N))
            _sum_dim0_kernel[grid](x, out, M, N,
                                   BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
            return out
        else:
            out = torch.empty((M,), device=x.device, dtype=x.dtype)
            BLOCK_M = 128
            BLOCK_N = 16
            grid = (triton.cdiv(M, BLOCK_M), 1)
            _sum_dim1_kernel[grid](x, out, M, N,
                                   BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
            return out
