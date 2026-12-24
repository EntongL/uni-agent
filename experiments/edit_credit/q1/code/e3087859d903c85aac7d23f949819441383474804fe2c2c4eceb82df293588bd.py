import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference operator (immutable reference.py):
#
#   weight       : (O, I) float32 nn.Parameter   O=output_features, I=input_features
#   input_tensor : (B, I) float32
#
#   probabilities = softmax(weight, dim=1)                      # unused
#   samples       = multinomial(probabilities, num_samples, ...) # unused (side effect)
#   result        = torch.mm(input_tensor, weight.t())          # RETURNED value
#
# The only tensor the operator returns is the matmul
#   result[b, o] = sum_k input[b, k] * weight[o, k]
# (the softmax/multinomial lines are dead for the returned value and are
# numerically invariant), so forward is a single fused Triton tl.dot GEMM.
# No torch.mm / torch.softmax / torch.multinomial is called in forward.
# ---------------------------------------------------------------------------


@triton.jit
def _mm_kernel(X, W, Y, B, I, O,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Y[b, o] = sum_k X[b, k] * W[o, k]   ==   torch.mm(X, W.t())

    X : (B, I) row-major
    W : (O, I) row-major  (the conv-style weight matrix; W[o, k] is the
          (o, k) element, so W is already the K-contiguous factor for the dot)
    Y : (B, O) row-major
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < B
    mask_n = offs_n < O

    # X tile (BM, BK): element (b, k) at X[b, k]
    x_ptrs = X + offs_m[:, None] * I + offs_k[None, :]
    # W tile (BK, BN): element (k, o) at W[o, k]  -> gather W + o*I + k
    w_ptrs = W + offs_k[:, None] + offs_n[None, :] * I

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, I, BK):
        a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK

    y_ptrs = Y + offs_m[:, None] * O + offs_n[None, :]
    tl.store(y_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples
        self.input_features = input_features
        self.output_features = output_features

    def forward(self, input_tensor):
        X = input_tensor
        W = self.weight
        I = self.input_features
        O = self.output_features
        B = X.shape[0]
        dev = X.device

        # Block sizes: powers of two covering the full extents (no min/max),
        # well under the 65535-program grid limit.
        BM = triton.next_power_of_2(B)
        BN = triton.next_power_of_2(O)
        BK = triton.next_power_of_2(I)

        result = torch.empty((B, O), device=dev, dtype=X.dtype)
        grid = (triton.cdiv(B, BM), triton.cdiv(O, BN))
        _mm_kernel[grid](X, W, result, B, I, O, BM=BM, BN=BN, BK=BK)
        return result
