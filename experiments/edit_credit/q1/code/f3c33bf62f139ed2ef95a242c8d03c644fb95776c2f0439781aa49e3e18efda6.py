import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _gemm_bias_kernel(A, B, C, bias,
                      M, N, K,
                      sam, sak, sbn, sbk, scm, scn,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    a_ptrs = A + (offs_m[:, None] * sam + offs_k[None, :] * sak)
    b_ptrs = B + (offs_n[None, :] * sbn + offs_k[:, None] * sbk)

    a_mask = mask_m[:, None]  # (BLOCK_M, 1)
    b_mask = mask_n[None, :]  # (1, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=A.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        k_mask = (offs_k[None, :] < K) if (pid_m * BLOCK_M + BLOCK_M > M or True) else None
        # Load A tile: (BLOCK_M, BLOCK_K)
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        # Load B tile: (BLOCK_K, BLOCK_N)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * sak
        b_ptrs += BLOCK_K * sbk
        offs_k += BLOCK_K

    # Add bias: bias shape (N,)
    bias_vals = tl.load(bias + offs_n, mask=mask_n, other=0.0)
    acc += bias_vals[None, :]

    c_ptrs = C + offs_m[:, None] * scm + offs_n[None, :] * scn
    c_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(c_ptrs, acc, mask=c_mask)


@triton.jit
def _log2_abs_kernel(X, Y, total_elements,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements
    x = tl.load(X + offs, mask=mask)
    y = tl.log2(tl.abs(x) + 1e-6)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.module_dict = nn.ModuleDict(
            {"linear1": nn.Linear(in_features, out_features),
             "linear2": nn.Linear(out_features, out_features)}
        )
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M, K = x.shape
        N1 = self.out_features
        N2 = self.out_features

        W1 = self.module_dict["linear1"].weight  # (N1, K)
        b1 = self.module_dict["linear1"].bias    # (N1,)
        W2 = self.module_dict["linear2"].weight  # (N2, N1)
        b2 = self.module_dict["linear2"].bias    # (N2,)

        x = x.contiguous()
        W1_c = W1.contiguous()
        W2_c = W2.contiguous()

        # Linear1: (M,K) @ (N1,K)^T + b1 -> (M, N1)
        h1 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        BM1 = min(triton.next_power_of_2(M), 128)
        BN1 = min(triton.next_power_of_2(N1), 128)
        BK1 = min(triton.next_power_of_2(K), 128)
        grid1 = (triton.cdiv(M, BM1), triton.cdiv(N1, BN1))
        _gemm_bias_kernel[grid1](
            x, W1_c, h1, b1, M, N1, K,
            x.stride(0), x.stride(1),
            W1_c.stride(0), W1_c.stride(1),
            h1.stride(0), h1.stride(1),
            BLOCK_M=BM1, BLOCK_N=BN1, BLOCK_K=BK1,
        )

        # Elementwise: log2(abs(h1) + 1e-6)
        h1_act = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        total_el = M * N1
        BLK_EW = 1024
        grid_ew = (triton.cdiv(total_el, BLK_EW),)
        _log2_abs_kernel[grid_ew](h1, h1_act, total_el, BLOCK_SIZE=BLK_EW)

        # Linear2: (M,N1) @ (N2,N1)^T + b2 -> (M, N2)
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        BM2 = min(triton.next_power_of_2(M), 128)
        BN2 = min(triton.next_power_of_2(N2), 128)
        BK2 = min(triton.next_power_of_2(N1), 128)
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(N2, BN2))
        _gemm_bias_kernel[grid2](
            h1_act, W2_c, out, b2, M, N2, N1,
            h1_act.stride(0), h1_act.stride(1),
            W2_c.stride(0), W2_c.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=BM2, BLOCK_N=BN2, BLOCK_K=BK2,
        )

        return out
