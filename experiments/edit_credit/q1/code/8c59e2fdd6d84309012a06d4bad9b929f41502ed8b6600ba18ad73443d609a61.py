import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _linear_elu_hardshrink_kernel(
    X, W, B, OUT,
    M, K, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Faithful fusion of the reference operator, computed entirely in fp32:
    #     out = F.hardshrink(F.elu(x @ W^T + b))
    #   Linear:     y = x @ W^T + b        (W is [N, K], X is [M, K])
    #   ELU:        y if y >= 0 else expf(y) - 1     (alpha = 1.0)
    #   hardshrink: v if |v| > 0.5 else 0           (lambda = 0.5)
    #
    # The GEMM operands are promoted to fp32 so the whole op (GEMM, ELU,
    # hardshrink) runs at full precision, matching the golden fp32 pipeline.
    # K is reduced with a standard BLOCK_K loop (a single 2048-wide dot would
    # overflow the NPU constant buffer).  The ELU negative branch uses the IEEE
    # libdevice expf so it matches PyTorch's golden expf elementwise -- this
    # operator is dominated by the hardshrink discontinuity at |v| = 0.5, where
    # the expf ULPs directly decide a keep/zero flip.  The result is fp32.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs).to(tl.float32)
        b = tl.load(w_ptrs).to(tl.float32)
        acc = tl.dot(a, tl.trans(b), acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    # Add bias: b[n] broadcast over m (fp32).
    b_vals = tl.load(B + offs_n).to(tl.float32)
    acc = acc + b_vals[None, :]

    # ELU on the fp32 accumulator (IEEE expf on the negative branch),
    # then hardshrink (lambda = 0.5).
    elu = tl.where(acc >= 0.0, acc, libdevice.expf(acc) - 1.0)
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

        # Compute the whole fused op at fp32 precision and return fp32 to
        # match the golden fp32 Linear output.
        out = torch.empty((M, N), device=x.device, dtype=torch.float32)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 64

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_elu_hardshrink_kernel[grid](
            x, weight, bias, out,
            M, K, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
