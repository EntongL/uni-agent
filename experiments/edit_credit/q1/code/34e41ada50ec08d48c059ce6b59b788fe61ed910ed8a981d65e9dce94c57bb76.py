import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_relu_linear_kernel(X, W, B, OUT,
                                 M, N, K,
                                 BLOCK_M: tl.constexpr,
                                 BLOCK_N: tl.constexpr,
                                 BLOCK_K: tl.constexpr,
                                 GROUP_M: tl.constexpr):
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
    w_ptrs = W + offs_k[:, None] * N + offs_bn[None, :]

    mask_m = offs_am < M

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        x = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptrs)
        acc = tl.dot(x, w, acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K * N

    bias = tl.load(B + offs_bn)
    acc += bias[None, :]

    # maximum(acc, 0)
    acc = tl.maximum(acc, 0.0)
    # softplus beta=1, threshold=20: where(acc>20) acc else log1p(exp(acc))
    sp = tl.where(acc > 20.0, acc, tl.log(1.0 + tl.exp(acc)))

    out_ptrs = OUT + offs_am[:, None] * N + offs_bn[None, :]
    tl.store(out_ptrs, sp.to(OUT.dtype.element_ty), mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        N = 512
        self.in_features = in_features
        self.N = N
        w = torch.empty(N, in_features)
        torch.nn.init.kaiming_uniform_(w, a=5 ** 0.5)
        self.register_buffer("weight", w)
        b = torch.empty(N)
        bound = (1.0 / in_features) ** 0.5
        b.uniform_(-bound, bound)
        self.register_buffer("bias", b)

    def forward(self, x):
        x = x.contiguous()
        w = self.weight
        b = self.bias
        M, K = x.shape
        N = self.N
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32
        GROUP_M = 8

        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _softplus_relu_linear_kernel[grid](
            x, w, b, out,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, GROUP_M=GROUP_M,
        )
        return out
