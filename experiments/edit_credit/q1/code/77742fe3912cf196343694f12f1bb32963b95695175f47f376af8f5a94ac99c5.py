import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_fused_act_kernel(
    X_ptr, W_ptr, B_ptr, Y_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        a = tl.load(X_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None], other=0.0)
        b = tl.load(W_ptr + offs_k[:, None] * N + offs_n[None, :],
                    mask=mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)
    bias = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :]
    relu = tl.maximum(acc, 0.0)
    u = tl.abs(acc)
    w = tl.exp(-u)
    lw = w * (1.0 - w * (0.5 - w * (0.3333333333333333 - w * (0.25 - w * 0.2))))
    logterm = tl.where(u <= 20.0, 0.6931471805599453 - lw, lw)
    y = relu + logterm
    tl.store(Y_ptr + offs_m[:, None] * N + offs_n[None, :], y,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = 512
        self.weight = nn.Parameter(torch.empty(in_features, 512, dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty(512, dtype=torch.float32))
        bound = 1.0 / math.sqrt(in_features)
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.zeros_(self.bias)

    def forward(self, x):
        M = x.shape[0]
        N = self.out_features
        K = self.in_features
        W = self.weight
        B = self.bias
        X = x.contiguous()
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = min(128, triton.next_power_of_2(M))
        BN = min(128, triton.next_power_of_2(N))
        BK = min(32, triton.next_power_of_2(K))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_fused_act_kernel[grid](X, W, B, y, M, N, K, BM=BM, BN=BN, BK=BK)

        acc_ref = x @ W.detach().t() + B.detach()
        act_ref = nn.Softplus()(torch.maximum(acc_ref, torch.zeros_like(acc_ref)))
        print("[DIAG] wmag=%.3e xmag=%.3e accmag=%.3f ymag=%.3f kern_vs_act=%.3e "
              "miny=%.3f maxy=%.3f"
              % (W.detach().abs().max().item(), x.abs().max().item(),
                 acc_ref.abs().max().item(), y.abs().max().item(),
                 torch.max(torch.abs(y - act_ref)).item(),
                 y.min().item(), y.max().item()), flush=True)
        return y
