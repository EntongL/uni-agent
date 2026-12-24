import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_abs_kernel(
    x1_ptr, x2_ptr, out_ptr,
    num_matrices, matrix_size,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # Output is [B, num_matrices, num_matrices].
    # x1: [B, num_matrices, matrix_size]  (M x K)
    # x2: [B, matrix_size, num_matrices]  (K x N)
    pid = tl.program_id(0)
    num_n = tl.cdiv(num_matrices, BLOCK_N)
    num_m = tl.cdiv(num_matrices, BLOCK_M)
    tiles_per_batch = num_m * num_n
    b = pid // tiles_per_batch
    rem = pid % tiles_per_batch
    m_tile = rem // num_n
    n_tile = rem % num_n

    offs_m = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < num_matrices
    n_mask = offs_n < num_matrices

    # x1[b, m, k]
    a_ptrs = x1_ptr + b * (num_matrices * matrix_size) \
        + offs_m[:, None] * matrix_size + offs_k[None, :]
    # x2[b, k, n]
    b_ptrs = x2_ptr + b * (matrix_size * num_matrices) \
        + offs_k[:, None] * num_matrices + offs_n[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, matrix_size, BLOCK_K):
        a = tl.load(a_ptrs,
                    mask=m_mask[:, None] & (offs_k[None, :] + k0 < matrix_size),
                    other=0.0)
        bm = tl.load(b_ptrs,
                     mask=(offs_k[:, None] + k0 < matrix_size) & n_mask[None, :],
                     other=0.0)
        acc += tl.dot(a, bm)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * num_matrices

    acc = tl.abs(acc)
    out_ptrs = out_ptr + b * (num_matrices * num_matrices) \
        + offs_m[:, None] * num_matrices + offs_n[None, :]
    tl.store(out_ptrs, acc.to(out_ptrs.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, batch_size, num_matrices, matrix_size):
        super(ModelNew, self).__init__()
        self.batch_size = batch_size
        self.num_matrices = num_matrices
        self.matrix_size = matrix_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, num_matrices, matrix_size = x1.shape
        out = torch.empty((B, num_matrices, num_matrices),
                          device=x1.device, dtype=x1.dtype)

        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32

        num_m = (num_matrices + BLOCK_M - 1) // BLOCK_M
        num_n = (num_matrices + BLOCK_N - 1) // BLOCK_N
        grid = (B * num_m * num_n,)

        _bmm_abs_kernel[grid](
            x1, x2, out,
            num_matrices, matrix_size,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return out
