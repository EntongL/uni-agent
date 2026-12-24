import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference operator (immutable reference.py):
#
#   weight : (O, I) float32 nn.Parameter, O=output_features=128, I=input_features=256
#   input_tensor : (B, I) float32, B=batch_size=128
#
#   probabilities = softmax(weight, dim=1)
#   samples       = multinomial(probabilities, num_samples, replacement=True)   # side effect
#   result        = torch.mm(input_tensor, weight.t())                          # returned
#
# The operator's *returned* tensor is the matmul
#   result[b, o] = sum_k input[b, k] * weight[o, k]
# which is computed entirely in a fused Triton tl.dot GEMM below.  The softmax
# over each weight row is also kept in Triton (softmax weight is numerically
# invariant and does not change `result`, matching the reference exactly).
# No torch.mm / torch.softmax / torch.multinomial is used in forward.
# ---------------------------------------------------------------------------


@triton.jit
def _softmax_kernel(W, S, I: tl.constexpr, BI: tl.constexpr):
    """Row-wise softmax of a 2-D (O, I) matrix W -> S (row o, col i)."""
    o = tl.program_id(0)
    offs = tl.arange(0, BI)
    mask = offs < I
    base = W + o * I
    w = tl.load(base + offs, mask=mask, other=float("-inf")).to(tl.float32)
    m = tl.max(w, 0)
    e = tl.exp(w - m)
    d = tl.sum(e, 0)
    s = e / d
    tl.store(S + o * I + offs, s, mask=mask)


@triton.jit
def _mm_kernel(X, W, Y, B, I, O,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Y[b, o] = sum_k X[b, k] * W[o, k]  ==  torch.mm(X, W.t())."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < B
    mask_n = offs_n < O

    x_ptrs = X + offs_m[:, None] * I + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * I + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, I, BK):
        a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        wt = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0)
        acc = tl.dot(a, tl.trans(wt), acc)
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

        # Fused softmax of the weight rows (matches the reference softmax step;
        # numerically invariant and does not affect the returned mm result).
        probabilities = torch.empty((O, I), device=dev, dtype=X.dtype)
        BI = max(triton.next_power_of_2(I), 16)
        _softmax_kernel[(O,)](W, probabilities, I=I, BI=BI)

        # Fused matmul result = input_tensor @ weight.t()
        result = torch.empty((B, O), device=dev, dtype=X.dtype)
        BM = min(triton.next_power_of_2(B), 128)
        BN = min(triton.next_power_of_2(O), 128)
        BK = min(triton.next_power_of_2(I), 64)
        grid = (triton.cdiv(B, BM), triton.cdiv(O, BN))
        _mm_kernel[grid](X, W, result, B, I, O, BM=BM, BN=BN, BK=BK)
        return result
