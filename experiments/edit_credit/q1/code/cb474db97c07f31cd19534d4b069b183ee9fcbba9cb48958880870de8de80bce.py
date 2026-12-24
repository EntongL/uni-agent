import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_elu_hardshrink_kernel(
    X,          # flat view [M*K] of x
    W,          # flat view [N*K] of weight
    B,          # [N]
    OUT,        # flat view [M*N] of the freshly allocated output buffer
    M, N, K,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    # Program (pid_m, pid_n) computes out[m, n] = hardshrink(elu(
    #     sum_k x[m,k]*W[n,k] + B[n])) for m in [pid_m*BM, +BM).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < M

    # X is a flat [M*K] view, so the (m,k) element is at offs_m*K + offs_k.
    x_ptrs = X + offs_m * K + offs_k
    w_ptrs = W + pid_n * K + offs_k

    acc = tl.zeros((BM,), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        w = tl.load(w_ptrs)
        acc += tl.sum(x.to(tl.float32) * w.to(tl.float32)[None, :], axis=1)
        x_ptrs += BK
        w_ptrs += BK

    b = tl.load(B + pid_n).to(tl.float32)
    y = acc + b
    # elu
    y = tl.where(y > 0.0, y, tl.exp(y) - 1.0)
    # hardshrink (lambda 0.5)
    y = tl.where(tl.abs(y) > 0.5, y, 0.0)

    # OUT is a flat [M*N] view, so out[m,n] is at offs_m*N + pid_n.
    out_ptrs = OUT + offs_m * N + pid_n
    tl.store(out_ptrs, y, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        N = w.shape[0]
        K = x.shape[-1]

        # Flatten the input (no copy: reshape of an NPU tensor is a view).
        Xf = x.reshape(-1)
        M = Xf.numel() // K
        Xf = Xf.reshape(M, K)

        # Allocate the output buffer at the reference output shape and dtype
        # (x @ W^T + b is elementwise [M, N], so it has x.shape and x.dtype).
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        # Flat [M*N] view of the same buffer; the kernel writes it directly,
        # so no reshape is ever performed on this buffer.
        out_flat = out.reshape(-1)

        BM = triton.next_power_of_2(M)
        BK = 128
        grid = (triton.cdiv(M, BM), N)
        _linear_elu_hardshrink_kernel[grid](
            Xf, w, b, out_flat, M, N, K,
            BM=BM, BK=BK,
        )
        return out
