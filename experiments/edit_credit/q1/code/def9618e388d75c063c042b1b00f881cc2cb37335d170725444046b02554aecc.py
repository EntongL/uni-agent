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
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    m0 = pid_m * BM
    n0 = pid_n * BN
    offs_m = m0 + tl.arange(0, BM)
    offs_n = n0 + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_base = X + b * stride_xb
    y_base = Y + b * stride_yb
    out_base = OUT + b * stride_ob

    x_ptrs = x_base + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    y_ptrs = y_base + offs_k[:, None] * stride_yk + offs_n[None, :] * stride_yn

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        k_off = k + offs_k
        k_mask = k_off < K
        xk = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        yk = tl.load(y_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.sum(xk[:, :, None] * yk[None, :, :], axis=1)
        x_ptrs += BK * stride_xk
        y_ptrs += BK * stride_yk

    acc = acc * acc  # square

    out_ptrs = out_base + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        out = torch.empty((B, M, N), dtype=x.dtype, device=x.device)

        # fixed sub-tiles; reduction over K stays exact for any K, N, M (incl. tiny).
        BM = 8
        BN = 8
        BK = 4

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_square_kernel[grid](
            x, y, out,
            B, M, K, N,
            x.stride(0), x.stride(1), x.stride(2),
            y.stride(0), y.stride(1), y.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            BM=BM, BN=BN, BK=BK,
        )
        return out
