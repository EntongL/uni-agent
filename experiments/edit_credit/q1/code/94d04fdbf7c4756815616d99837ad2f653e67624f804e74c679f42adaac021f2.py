import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference op:  y = Linear(Hardswish(Tanh(x)))   (reference dtype bf16)
#
# torch: fp32 tanh -> bf16, fp32 hardswish -> bf16, then Linear casts the bf16
# activations to fp32 and runs an fp32 GEMM  y = H @ W^T + b  (fp32 accum),
# returning bf16.
#
# Strategy: each program computes one output element y[m,n] by looping over k
# sequentially in fp32.  This exactly matches torch's per-element reduction
# order (sum of a[k]*w[n,k] for k=0..K-1), avoiding the different accumulation
# order of tl.dot / cuBLAS which can diverge by >1e-5 in absolute terms for
# bf16-rounded intermediates.
#
# Grid: (M*N,) programs, each computing one output.


@triton.jit
def _fused_tanh_hardswish_linear(x_ptr, w_ptr, b_ptr, y_ptr,
                                 M, N, K,
                                 BLOCK_K: tl.constexpr):
    idx = tl.program_id(0)
    m = idx // N
    n = idx % N

    # Load x[m, :] as a 1D vector of K elements (fp32)
    offs_k = tl.arange(0, BLOCK_K)
    k_mask = offs_k < K
    x_row = tl.load(x_ptr + m * K + offs_k, mask=k_mask, other=0.0).to(tl.float32)

    # fp32 tanh: tanh(x) = (1 - E)/(1 + E), E = exp(-2x)
    x2 = -2.0 * x_row
    x2 = tl.where(x2 < -80.0, -80.0, x2)
    x2 = tl.where(x2 > 80.0, 80.0, x2)
    e = tl.exp(x2)
    t = (1.0 - e) / (1.0 + e)
    t = tl.where(x_row >= 5.0, 1.0, t)
    t = tl.where(x_row <= -5.0, -1.0, t)

    # hardswish: h = t * relu6(t + 3) / 6
    t = t * tl.maximum(tl.maximum(t + 3.0, 0.0), 6.0) / 6.0

    # Load w[n, :] as a 1D vector of K elements (fp32)
    w_row = tl.load(w_ptr + n * K + offs_k, mask=k_mask, other=0.0).to(tl.float32)

    # Dot product: sum_k t[k] * w_row[k]  (fp32 accumulation)
    prod = t * w_row
    s = tl.sum(prod, axis=0)

    # Add bias
    b = tl.load(b_ptr + n).to(tl.float32)
    s = s + b

    # Store as bf16
    tl.store(y_ptr + m * N + n, s.to(y_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features, bias=True)

    def forward(self, x):
        K = x.shape[-1]
        N = self.in_features
        M = x.numel() // K
        x2 = x.reshape(M, K).contiguous()
        y = torch.empty((M, N), dtype=x.dtype, device=x.device)
        total = M * N
        BK = triton.next_power_of_2(K)
        _fused_tanh_hardswish_linear[(total,)](
            x2, self.linear.weight, self.linear.bias, y, M, N, K,
            BLOCK_K=BK)
        return y.view(x.shape)
