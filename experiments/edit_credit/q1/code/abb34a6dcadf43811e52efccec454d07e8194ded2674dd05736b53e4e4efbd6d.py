import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _silu_expm1_gemm_kernel(A, B, C, M, N, K,
                            stride_am, stride_ak, stride_bn, stride_bk, stride_cm, stride_cn,
                            BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr):
    # C = expm1(silu(A @ B^T)); A=(M,K) fp16, B=(N,K) fp16 nn.Linear weight, C fp16.
    # fp32 accumulator + fp16 rounding + fused fp16 SiLU/expm1 (mirrors F.linear + SiLU + expm1).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = A + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B + (offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk)
    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk
    h = acc.to(C.dtype.element_ty)            # fp16 linear (== F.linear value)
    h = (h * tl.sigmoid(h)).to(C.dtype.element_ty)   # SiLU in fp16
    h = tl.exp(h.to(tl.float32)).to(C.dtype.element_ty) - C.dtype.element_ty(1)  # expm1 in fp16
    c_ptrs = C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, h)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight.contiguous()  # (N, K)
        M, K = x.shape
        N = w.shape[0]
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BM = BN = BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _silu_expm1_gemm_kernel[grid](
            x, w, out, M, N, K,
            x.stride(0), x.stride(1),
            w.stride(0), w.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_SIZE_M=BM, BLOCK_SIZE_N=BN, BLOCK_SIZE_K=BK,
        )
        return out
