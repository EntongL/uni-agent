import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_elu_hardshrink_kernel(
    X, W, B, OUT,
    M, K, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Faithful fusion of the reference:  out = F.hardshrink(F.elu(x @ W^T + b))
    #   Linear:     y = x @ W^T + b        (W is [N, K], X is [M, K])
    #   ELU:        y if y >= 0 else exp(y) - 1     (alpha = 1.0)
    #   hardshrink: v if |v| > 0.5 else 0           (lambda = 0.5)
    #
    # The whole GEMM is accumulated in fp32.  K is reduced with a single
    # tl.dot per output tile (BLOCK_K == K), i.e. a fully serial K reduction,
    # which most closely matches the canonical GEMM accumulation order and so
    # keeps the ELU/hardshrink elementwise boundary as close to the golden fp32
    # Linear as a portably-writable Triton kernel can.  The single cast to OUT's
    # element type happens only at the store.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, tl.trans(b), acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    # Add bias: b[n] broadcast over m.
    b_vals = tl.load(B + offs_n)
    acc = acc + b_vals[None, :]

    # ELU on the fp32 accumulator, then hardshrink (lambda = 0.5).
    elu = tl.where(acc >= 0.0, acc, tl.exp(acc) - 1.0)
    hs = tl.where(tl.abs(elu) > 0.5, elu, 0.0)

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, hs.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias

        x = x.contiguous()
        M, K = x.shape
        N = self.out_features

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 64
        BLOCK_N = 64
        # Fully serial K reduction: one tl.dot over the whole in_features dim.
        BLOCK_K = K

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_elu_hardshrink_kernel[grid](
            x, weight, bias, out,
            M, K, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
