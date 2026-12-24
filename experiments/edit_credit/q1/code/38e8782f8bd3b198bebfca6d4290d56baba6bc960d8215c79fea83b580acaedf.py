import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _gemm_bias_rowkernel(A, B, C, bias,
                         M, N, K,
                         sam, sak, sbn, sbk, scm, scn,
                         BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # Each program handles one row m and a block of N columns
    # C[m, n] = sum_k A[m, k] * B[n, k] + bias[n]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m = pid_m
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for k_start in range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K

        # Load A[m, k_start:k_start+BLOCK_K] -> (BLOCK_K,)
        a_ptrs = A + m * sam + offs_k * sak
        a_mask = mask_k
        a_vec = tl.load(a_ptrs, mask=a_mask, other=0.0)  # (BLOCK_K,)

        # Load B[n, k] for n in offs_n, k in offs_k -> (BLOCK_K, BLOCK_N)
        b_ptrs = B + offs_n[None, :] * sbn + offs_k[:, None] * sbk
        b_mask = mask_k[:, None] & mask_n[None, :]
        b_tile = tl.load(b_ptrs, mask=b_mask, other=0.0)  # (BLOCK_K, BLOCK_N)

        # Element-wise multiply and sum over K
        # a_vec: (BLOCK_K,), b_tile: (BLOCK_K, BLOCK_N)
        # product: (BLOCK_K, BLOCK_N), sum over axis 0 -> (BLOCK_N,)
        product = a_vec[:, None] * b_tile  # (BLOCK_K, BLOCK_N)
        acc += tl.sum(product, axis=0)

    # Add bias
    bias_vals = tl.load(bias + offs_n, mask=mask_n, other=0.0)
    acc += bias_vals

    # Store
    c_ptrs = C + m * scm + offs_n * scn
    tl.store(c_ptrs, acc, mask=mask_n)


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
        BN1 = min(triton.next_power_of_2(N1), 128)
        BK1 = min(triton.next_power_of_2(K), 64)
        grid1 = (M, triton.cdiv(N1, BN1))
        _gemm_bias_rowkernel[grid1](
            x, W1_c, h1, b1, M, N1, K,
            x.stride(0), x.stride(1),
            W1_c.stride(0), W1_c.stride(1),
            h1.stride(0), h1.stride(1),
            BLOCK_N=BN1, BLOCK_K=BK1,
        )

        # Elementwise: log2(abs(h1) + 1e-6)
        h1_act = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        total_el = M * N1
        BLK_EW = 1024
        grid_ew = (triton.cdiv(total_el, BLK_EW),)
        _log2_abs_kernel[grid_ew](h1, h1_act, total_el, BLOCK_SIZE=BLK_EW)

        # Linear2: (M,N1) @ (N2,N1)^T + b2 -> (M, N2)
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        BN2 = min(triton.next_power_of_2(N2), 128)
        BK2 = min(triton.next_power_of_2(N1), 64)
        grid2 = (M, triton.cdiv(N2, BN2))
        _gemm_bias_rowkernel[grid2](
            h1_act, W2_c, out, b2, M, N2, N1,
            h1_act.stride(0), h1_act.stride(1),
            W2_c.stride(0), W2_c.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_N=BN2, BLOCK_K=BK2,
        )

        return out
