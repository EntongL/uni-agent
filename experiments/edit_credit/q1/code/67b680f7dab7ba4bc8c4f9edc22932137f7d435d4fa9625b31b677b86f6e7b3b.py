import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_softplus_kernel(X, W, B, OUT,
                                 M, N, K,
                                 BLOCK_M: tl.constexpr,
                                 BLOCK_N: tl.constexpr,
                                 BLOCK_K: tl.constexpr,
                                 GROUP_M: tl.constexpr):
    # X: (M,K) contiguous, W: (N,K) contiguous, B: (N,), OUT: (M,N) contiguous
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n

    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_bn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = X + offs_am[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_bn[:, None] * K + offs_k[None, :]

    mask_m = offs_am < M
    mask_n = offs_bn < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(B + offs_bn, mask=mask_n, other=0.0)
    acc = acc + bias[None, :].to(tl.float32)

    # maximum(acc, 0)
    acc = tl.maximum(acc, 0.0)
    # softplus beta=1, threshold=20: where(acc>20) acc else log1p(exp(acc))
    sp = tl.where(acc > 20.0, acc, tl.log(1.0 + tl.exp(acc)))

    out_ptrs = OUT + offs_am[:, None] * N + offs_bn[None, :]
    tl.store(out_ptrs, sp.to(OUT.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear1 = nn.Linear(in_features, 512)
        self.softplus = nn.Softplus()
        self.N = 512

    def forward(self, x):
        x = x.contiguous()
        w = self.linear1.weight.contiguous()
        b = self.linear1.bias
        M, K = x.shape
        N = self.N
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32
        GROUP_M = 8

        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _linear_relu_softplus_kernel[grid](
            x, w, b, out,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, GROUP_M=GROUP_M,
        )
        return out
