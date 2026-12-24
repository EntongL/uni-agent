import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_relu_fused_kernel(
    lin_ptr,          # [M, N] pre-activation (linear1 output), contiguous
    out_ptr,          # [M, N] result
    M, N,
    BLK_M: tl.constexpr,
    BLK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLK_M + tl.arange(0, BLK_M)
    offs_n = pid_n * BLK_N + tl.arange(0, BLK_N)
    offs_m = tl.max_contiguous(tl.multiple_of(offs_m % M, BLK_M), BLK_M)
    offs_n = tl.max_contiguous(tl.multiple_of(offs_n % N, BLK_N), BLK_N)

    ptrs = lin_ptr + offs_m[:, None] * N + offs_n[None, :]
    lin = tl.load(ptrs)

    relu = tl.maximum(lin, 0.0)
    # softplus(relu) = log(1 + exp(relu)); relu >= 0 so this branch is exact
    sp = tl.log(1.0 + tl.exp(relu))

    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], sp)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear1 = nn.Linear(in_features, 512)
        self.softplus = nn.Softplus()
        self.in_features = in_features
        self.out_features = 512

    def forward(self, x):
        # Linear (keep torch autotuned GEMM): x @ W^T + b
        W = self.linear1.weight
        b = self.linear1.bias
        lin = torch.mm(x, W.t())
        lin = lin + b

        x = lin.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty_like(x)

        BLK_M = 16
        BLK_N = 16
        grid = (triton.cdiv(M, BLK_M), triton.cdiv(N, BLK_N))
        _softplus_relu_fused_kernel[grid](x, out, M, N, BLK_M=BLK_M, BLK_N=BLK_N)
        return out
