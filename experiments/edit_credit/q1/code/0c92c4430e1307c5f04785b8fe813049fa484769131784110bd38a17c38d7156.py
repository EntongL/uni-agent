import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _relu_kernel(Yp, Op, M, N, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    y = tl.load(Yp + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0).to(tl.float32)
    tl.store(Op + offs_m[:, None] * N + offs_n[None, :],
             tl.maximum(y, 0.0).to(Op.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, N = x.shape[0], self.linear.out_features
        y = F.gelu(self.linear(x.contiguous()))
        out = torch.empty_like(y)
        BM = 64
        BN = 64
        if M < BM:
            BM = max(16, triton.next_power_of_2(M))
        if N < BN:
            BN = max(16, triton.next_power_of_2(N))
        _relu_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](y, out, M, N, BM=BM, BN=BN)
        return out
