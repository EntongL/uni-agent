import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_ab, stride_am, stride_ak,
    stride_bb, stride_bk, stride_bn,
    stride_cb, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    m_mask = rm < M
    n_mask = rn < N
    k_mask = rk < K

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a_ptrs = a_ptr + b * stride_ab + rm[:, None] * stride_am + rk[None, :] * stride_ak
        b_ptrs = b_ptr + b * stride_bb + rk[:, None] * stride_bk + rn[None, :] * stride_bn
        a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        bmat = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.sum(a[:, :, None] * bmat[None, :, :], axis=1)

    acc = acc * acc

    c_ptrs = c_ptr + b * stride_cb + rm[:, None] * stride_cm + rn[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        c = torch.empty((B, M, N), dtype=x.dtype, device=x.device)

        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_K = triton.next_power_of_2(K)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), B)
        _bmm_square_kernel[grid](
            x, y, c,
            M, N, K,
            x.stride(0), x.stride(1), x.stride(2),
            y.stride(0), y.stride(1), y.stride(2),
            c.stride(0), c.stride(1), c.stride(2),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return c
