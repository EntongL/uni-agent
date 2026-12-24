import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    APPLY_RELU: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = w_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for _k in range(0, tl.cdiv(K, BLOCK_K)):
        xk = tl.load(x_ptrs)
        wk = tl.load(w_ptrs)
        acc = tl.dot(xk, wk, acc)
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    acc = acc + tl.load(b_ptr + offs_n)[None, :]
    if APPLY_RELU:
        acc = tl.maximum(acc, 0.0)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


@triton.jit
def _clamp_kernel(
    x_ptr, out_ptr,
    numel, clamp_min, clamp_max,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = tl.maximum(v, clamp_min)
    v = tl.minimum(v, clamp_max)
    tl.store(out_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clamp_min, clamp_max, module_dict):
        super().__init__()
        self.module_dict = nn.ModuleDict(module_dict)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.in_features = in_features
        self.out_features = out_features

        l1 = module_dict["linear1"]
        l2 = module_dict["linear2"]
        self.l1_weight = l1.weight  # (out, in)
        self.l1_bias = l1.bias
        self.l2_weight = l2.weight  # (in, out)
        self.l2_bias = l2.bias

    def forward(self, x):
        BM = 64
        BN = 64
        BK = 64

        M1, K1 = x.shape
        N1 = self.l1_weight.shape[0]
        h1 = torch.empty((M1, N1), dtype=x.dtype, device=x.device)
        _linear_relu_kernel[(triton.cdiv(M1, BM), triton.cdiv(N1, BN))](
            x, self.l1_weight, self.l1_bias, h1,
            M1, N1, K1,
            x.stride(0), x.stride(1),
            self.l1_weight.stride(0), self.l1_weight.stride(1),
            BM, BN, BK,
            True,
        )

        M2, K2 = h1.shape
        N2 = self.l2_weight.shape[0]
        h2 = torch.empty((M2, N2), dtype=h1.dtype, device=h1.device)
        _linear_relu_kernel[(triton.cdiv(M2, BM), triton.cdiv(N2, BN))](
            h1, self.l2_weight, self.l2_bias, h2,
            M2, N2, K2,
            h1.stride(0), h1.stride(1),
            self.l2_weight.stride(0), self.l2_weight.stride(1),
            BM, BN, BK,
            False,
        )

        numel = h2.numel()
        out = torch.empty_like(h2)
        BLOCK_SIZE = 1024
        _clamp_kernel[(triton.cdiv(numel, BLOCK_SIZE),)](
            h2, out, numel,
            self.clamp_min, self.clamp_max,
            BLOCK_SIZE,
        )
        return out
