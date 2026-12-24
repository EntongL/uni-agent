import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_elu_kernel(
    X, W, B, Y,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_ym, stride_yn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = W + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    if EVEN_K:
        for _ in range(0, K, BK):
            x = tl.load(x_ptrs)
            w = tl.load(w_ptrs)
            acc += tl.dot(x, w)
            x_ptrs += BK * stride_xk
            w_ptrs += BK * stride_wk
    else:
        for _ in range(0, K, BK):
            k_mask = offs_k < K
            x = tl.load(x_ptrs, mask=k_mask[None, :], other=0.0)
            w = tl.load(w_ptrs, mask=k_mask[:, None], other=0.0)
            acc += tl.dot(x, w)
            x_ptrs += BK * stride_xk
            w_ptrs += BK * stride_wk

    bias = tl.load(B + offs_n).to(tl.float32)
    acc = acc + bias[None, :]

    # NPU-style float16 expm1 ELU (alpha=1): x if x>0 else (exp(x)-1) in fp16
    pos = tl.where(acc > 0.0, acc, 0.0)
    neg = tl.where(acc > 0.0, 0.0, (tl.exp(acc) - 1.0).to(tl.float16).to(tl.float32))
    elu = pos + neg

    y_ptrs = Y + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    m_mask = offs_m < M
    n_mask = offs_n < N
    tl.store(y_ptrs, elu.to(Y.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        x = x.contiguous()
        w = self.linear.weight.contiguous()  # [N, K]
        b = self.linear.bias.contiguous()    # [N]

        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 32
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_elu_kernel[grid](
            x, w, b, y,
            M, N, K,
            x.stride(0), x.stride(1),
            w.stride(0), w.stride(1),
            y.stride(0), y.stride(1),
            BM=BM, BN=BN, BK=BK,
            EVEN_K=(K % BK == 0),
        )
        return y
