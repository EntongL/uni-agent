import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_act_kernel(
    X_ptr, Gamma_ptr, Beta_ptr, Out_ptr,
    M, N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    # BatchNorm1d in TRAIN mode: per-feature mean/var computed over the batch
    # dimension (M rows), then GELU (erf form) then ReLU.
    # Each program handles one feature column and loops over the batch (M) to
    # accumulate the sum and sum-of-squares, then loops again to normalize.
    pid = tl.program_id(0)
    col = pid

    # Pass 1: accumulate sum and sumsq over the batch for this feature.
    acc_sum = 0.0
    acc_sumsq = 0.0
    for m in range(0, M):
        x = tl.load(X_ptr + m * N + col).to(tl.float32)
        acc_sum += x
        acc_sumsq += x * x

    mean = acc_sum / M
    # Unbiased variance (BatchNorm uses unbiased=True by default).
    var = (acc_sumsq - M * mean * mean) / (M - 1)
    inv_std = 1.0 / tl.sqrt(var + eps)

    gamma = tl.load(Gamma_ptr + col).to(tl.float32)
    beta = tl.load(Beta_ptr + col).to(tl.float32)

    # Pass 2: normalize, GELU (erf), ReLU.
    for m in range(0, M):
        x = tl.load(X_ptr + m * N + col).to(tl.float32)
        xn = (x - mean) * inv_std
        y = gamma * xn + beta
        # GELU exact: 0.5 * y * (1 + erf(y / sqrt(2)))
        gelu = 0.5 * y * (1.0 + tl.math.erf(y * 0.7071067811865476))
        out = tl.maximum(gelu, 0.0)
        tl.store(Out_ptr + m * N + col, out.to(Out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        # Mirror the reference's parameter layout so state_dict matches.
        self.gemm = nn.Linear(in_features, out_features)
        self.batch_norm = nn.BatchNorm1d(out_features)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features

        # GEMM: x @ W^T + B (correct on the NPU backend).
        C = torch.nn.functional.linear(x, self.gemm.weight, self.gemm.bias)
        C = C.contiguous()

        gamma = self.batch_norm.weight
        beta = self.batch_norm.bias
        eps = self.batch_norm.eps

        out = torch.empty_like(C)
        grid = (N,)
        _bn_act_kernel[grid](
            C, gamma, beta, out,
            M, N, eps,
            BLOCK_SIZE=1024,
        )
        return out
