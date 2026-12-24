import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(
    X, Y, OUT,
    B, M, K, N,
    stride_xb, stride_xm, stride_xk,
    stride_yb, stride_yk, stride_yn,
    stride_ob, stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_base = X + b * stride_xb
    y_base = Y + b * stride_yb
    out_base = OUT + b * stride_ob

    x_ptrs = x_base + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    y_ptrs = y_base + offs_k[:, None] * stride_yk + offs_n[None, :] * stride_yn

    m_mask = offs_m < M
    n_mask = offs_n < N
    k_mask = offs_k < K

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        kmask2 = (offs_k < K) & (offs_k >= 0)  # valid K slice for this iteration
        xk = tl.load(x_ptrs, mask=(m_mask[:, None] & kmask2[None, :]), other=0.0)
        yk = tl.load(y_ptrs, mask=(kmask2[:, None] & n_mask[None, :]), other=0.0)
        acc += tl.sum(xk[:, :, None] * yk[None, :, :], axis=1)
        offs_k += BLOCK_K
        x_ptrs += BLOCK_K * stride_xk
        y_ptrs += BLOCK_K * stride_yk

    acc = acc * acc  # square

    out_ptrs = out_base + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, acc, mask=(m_mask[:, None] & n_mask[None, :]))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        out = torch.empty((B, M, N), dtype=x.dtype, device=x.device)

        # elementwise reduction over K -> exact for any K (incl. K < 16), no tl.dot.
        BM = triton.next_power_of_2(max(M, 1))
        BN = triton.next_power_of_2(max(N, 1))
        BK = triton.next_power_of_2(max(K, 1))

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_square_kernel[grid](
            x, y, out,
            B, M, K, N,
            x.stride(0), x.stride(1), x.stride(2),
            y.stride(0), y.stride(1), y.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )
        return out
