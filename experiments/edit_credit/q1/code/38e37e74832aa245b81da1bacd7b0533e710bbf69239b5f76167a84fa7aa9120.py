import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_linear_bf16_kernel(hs_ptr, w_ptr, out_ptr,
                                  M, N, K,
                                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                                  BLOCK_K: tl.constexpr):
    # hs : (M, K) bf16 = Hardswish(Tanh(x)) computed exactly in bf16 on host
    # w  : (N, K) bf16 = nn.Linear weight
    # out[m, n] = sum_k hs[m, k] * w[n, k]  (bf16 operands -> exact bf16 products)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    hs_ptrs = hs_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(hs_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0)
        acc += tl.dot(a, tl.trans(b))
        hs_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        w = self.linear.weight
        K = self.linear.in_features
        N = self.linear.out_features

        x2d = x.reshape(-1, K)
        M = x2d.shape[0]
        # Compute the activation exactly in bf16 so the bf16 GEMM products
        # match the reference bf16 Linear inputs element-wise.
        xb = x2d.to(torch.bfloat16)
        th = torch.tanh(xb)
        hs = torch.nn.functional.hardswish(th)

        out = torch.empty((M, N), dtype=xb.dtype, device=x2d.device)

        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _hardswish_linear_bf16_kernel[grid](
            hs, w, out,
            M, N, K,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
            num_warps=4,
        )
        return out.reshape(x.shape)
