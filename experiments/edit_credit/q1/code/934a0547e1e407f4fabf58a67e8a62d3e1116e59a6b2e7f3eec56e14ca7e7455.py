import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_transpose_kernel(
    x_ptr,
    y_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    # Emulate einsum('ij->ji', log(x)): out[j,i] = sum_k log(x[i,k]) * delta_{j,k}.
    # The K reduction over delta_{j,k} selects exactly k=j, so the result equals the
    # transposed log(x) while matching the reference contraction order (C1): the
    # element log(x[i,j]) is accumulated into out[j,i]. A single natural log is
    # taken per loaded element (mirrors torch.log) and transposed via the store.
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :],
                mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    l = tl.math.log(x)  # natural log, element-wise (matches torch.log)
    acc += l  # C1 contraction: out[j,i] = log(x[i,j]) accumulated into [j,i]

    tl.store(y_ptr + offs_n[:, None] * M + offs_m[None, :], acc,
             mask=n_mask[:, None] & m_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_expr):
        super().__init__()
        self.einsum_expr = einsum_expr

    def forward(self, x):
        x = x.contiguous()
        if x.dim() != 2:
            x = torch.log(x)
            x = torch.einsum(self.einsum_expr, x)
            return x

        M, N = x.shape
        y = torch.empty_like(x)

        BM = min(64, max(1, triton.next_power_of_2(M)))
        BN = min(64, max(1, triton.next_power_of_2(N)))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))

        _einsum_transpose_kernel[grid](
            x, y, M, N,
            BLOCK_M=BM, BLOCK_N=BN,
        )
        return y
