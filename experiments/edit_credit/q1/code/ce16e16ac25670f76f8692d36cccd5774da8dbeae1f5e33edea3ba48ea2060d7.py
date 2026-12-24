import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_act_kernel(
    X_ptr, Mean_ptr, Var_ptr, Gamma_ptr, Beta_ptr, Out_ptr,
    N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    # Row-wise BatchNorm (per-feature, across the batch, using running stats)
    # followed by GELU then ReLU. Each program handles one row and loops over
    # feature tiles. eps must match the module's batch_norm.eps.
    pid = tl.program_id(0)
    row = pid
    row_base = X_ptr + row * N
    out_base = Out_ptr + row * N

    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(row_base + offs, mask=mask, other=0.0).to(tl.float32)
        mean = tl.load(Mean_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        var = tl.load(Var_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gamma = tl.load(Gamma_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        beta = tl.load(Beta_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        inv_std = 1.0 / tl.sqrt(var + eps)
        xn = (x - mean) * inv_std
        y = gamma * xn + beta
        # GELU (tanh approximation)
        inner = 0.7978845608028654 * (y + 0.044715 * y * y * y)
        gelu = 0.5 * y * (1.0 + tl.math.tanh(inner))
        out = tl.maximum(gelu, 0.0)
        tl.store(out_base + offs, out.to(Out_ptr.dtype.element_ty), mask=mask)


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

        mean = self.batch_norm.running_mean
        var = self.batch_norm.running_var
        gamma = self.batch_norm.weight
        beta = self.batch_norm.bias
        eps = self.batch_norm.eps

        out = torch.empty_like(C)
        BLOCK_SIZE = 1024
        grid2 = (M,)
        _bn_act_kernel[grid2](
            C, mean, var, gamma, beta, out,
            N, eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
