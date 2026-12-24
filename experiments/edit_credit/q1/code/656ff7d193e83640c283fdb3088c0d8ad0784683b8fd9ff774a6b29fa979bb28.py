import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(
    X, Y, C,
    B, M, N, K,
    stride_xb, stride_xm, stride_xk,
    stride_yb, stride_yk, stride_yn,
    stride_cb, stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N
    k_mask = offs_k < K

    x_base = X + pid_b * stride_xb + offs_m[:, None] * stride_xm
    y_base = Y + pid_b * stride_yb + offs_n[None, :] * stride_yn

    acc = tl.zeros((BM, BN), dtype=C.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BK)):
        x = tl.load(x_base + offs_k[None, :] * stride_xk,
                    mask=(m_mask[:, None] & k_mask[None, :]), other=0.0)
        y = tl.load(y_base + offs_k[:, None] * stride_yk,
                    mask=(k_mask[:, None] & n_mask[None, :]), other=0.0)
        acc += tl.sum(x[:, :, None] * y[None, :, :], 1)

    acc = acc * acc

    c_ptrs = C + pid_b * stride_cb + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc, mask=(m_mask[:, None] & n_mask[None, :]))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        B, M, K = x.shape
        _, _, N = y.shape
        c = torch.empty((B, M, N), device=x.device, dtype=x.dtype)

        BM = min(triton.next_power_of_2(M), 16)
        BN = min(triton.next_power_of_2(N), 16)
        BK = min(triton.next_power_of_2(K), 16)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_square_kernel[grid](
            x, y, c,
            B, M, N, K,
            x.stride(0), x.stride(1), x.stride(2),
            y.stride(0), y.stride(1), y.stride(2),
            c.stride(0), c.stride(1), c.stride(2),
            BM=BM, BN=BN, BK=BK,
        )
        return c
