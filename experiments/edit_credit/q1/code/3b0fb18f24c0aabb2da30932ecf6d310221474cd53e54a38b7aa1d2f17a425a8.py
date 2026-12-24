import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(x_ptr, out_ptr, M, N, C,
                              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                              BLOCK_C: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m0 = pid_m * BLOCK_M
    n0 = pid_n * BLOCK_N

    m_idx = m0 + tl.arange(0, BLOCK_M)
    n_idx = n0 + tl.arange(0, BLOCK_N)
    m_mask = m_idx < M
    n_mask = n_idx < N

    # sum over dim C -> S[m, n]
    s = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for c0 in range(0, C, BLOCK_C):
        c_idx = c0 + tl.arange(0, BLOCK_C)
        c_mask = c_idx < C
        offs = (m_idx[:, None] * N + n_idx[None, :]) * C + c_idx[None, None]
        mask = (m_mask[:, None] & n_mask[None, :] & c_mask[None, None])
        v = tl.load(x_ptr + offs, mask=mask, other=0.0)
        s += tl.sum(v.to(tl.float32), axis=2)

    # softmax over dim N (last dim of S)
    row_max = tl.max(s, axis=1)
    exp = tl.exp(s - row_max[:, None])
    denom = tl.sum(exp, axis=1)
    softmax = exp / denom[:, None]

    # tril: keep where n <= m
    tril_mask = n_idx[None, :] <= m_idx[:, None]
    result = tl.where(tril_mask, softmax, 0.0)

    out_offs = m_idx[:, None] * N + n_idx[None, :]
    out_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(out_ptr + out_offs, result, mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        out = torch.empty_like(x)
        # sum over dim self.num_dims, then softmax over last dim, then tril
        # reference: sum(dim=num_dims) -> shape without that dim
        # Here num_dims=2, input (16,32,64) -> sum over dim2 -> (16,32)
        # but out must match reference return shape. Reference returns (16,32).
        ndim = x.dim()
        if self.num_dims == ndim - 1:
            # sum over last dim -> 2D result (M, N)
            M = shape[0]
            N = shape[1]
            C = shape[2]
            result = torch.empty((M, N), dtype=x.dtype, device=x.device)
            BLOCK_M = 32
            BLOCK_N = 32
            BLOCK_C = 64
            grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
            _sum_softmax_tril_kernel[grid](
                x, result, M, N, C,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C,
            )
            return result
        # fallback: pure torch for other dims
        y = torch.sum(x, dim=self.num_dims)
        y = torch.softmax(y, dim=-1)
        y = torch.tril(y)
        return y
