import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(
    X, Y, Out,
    M, N, K,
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

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + b * stride_xb + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    y_ptrs = Y + b * stride_yb + offs_k[:, None] * stride_yk + offs_n[None, :] * stride_yn

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        x = tl.load(x_ptrs, mask=(mask_m[:, None] & mask_k[None, :]), other=0.0)
        y = tl.load(y_ptrs, mask=(mask_k[:, None] & mask_n[None, :]), other=0.0)
        acc += tl.dot(x, y)
        x_ptrs += BK * stride_xk
        y_ptrs += BK * stride_yk

    acc = acc * acc

    out_ptrs = Out + b * stride_ob + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, acc, mask=(mask_m[:, None] & mask_n[None, :]))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)

        BM = 16 if M < 16 else 32
        BN = 16 if N < 16 else 32
        BK = 16 if K < 16 else 32

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_square_kernel[grid](
            x, y, out,
            M, N, K,
            x.stride(0), x.stride(1), x.stride(2),
            y.stride(0), y.stride(1), y.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            BM=BM, BN=BN, BK=BK,
        )
        return out
