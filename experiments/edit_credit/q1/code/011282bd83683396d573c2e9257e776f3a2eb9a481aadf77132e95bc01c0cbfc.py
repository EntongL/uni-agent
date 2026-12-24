import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_bias_kernel(A, B, C, bias,
                      M, N, K,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # A is (M, K), B is (N, K) we compute A @ B^T + bias
    # A pointer: A + offs_m[:, None] * K + offs_k[None, :]
    # B pointer: B + offs_n[:, None] * K + offs_k[None, :]  (B is out_features x in_features for linear)
    a_mask_m = offs_m < M
    b_mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=A.dtype.element_ty)

    for k_start in range(0, K, BLOCK_K):
        k_mask = (k_start + offs_k) < K
        a_mask = a_mask_m[:, None] & k_mask[None, :]
        b_mask = b_mask_n[:, None] & k_mask[None, :]

        a_ptrs = A + (offs_m[:, None] * K + (k_start + offs_k)[None, :])
        b_ptrs = B + (offs_n[None, :] * K + (k_start + offs_k)[:, None])

        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)

        acc += tl.dot(a, b)

    # Add bias
    bias_mask = offs_n < N
    b_vals = tl.load(bias + offs_n, mask=bias_mask, other=0.0)
    acc += b_vals[None, :]

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    c_mask = a_mask_m[:, None] & b_mask_n[None, :]
    tl.store(c_ptrs, acc, mask=c_mask)


@triton.jit
def _log2_abs_kernel(X, Y, total_elems,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elems
    x = tl.load(X + offs, mask=mask)
    y = tl.log2(tl.abs(x) + 1e-6)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.module_dict = nn.ModuleDict(
            {"linear1": nn.Linear(in_features, out_features), "linear2": nn.Linear(out_features, out_features)}
        )
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M = x.shape[0]
        K1 = self.in_features
        N1 = self.out_features
        K2 = self.out_features
        N2 = self.out_features

        W1 = self.module_dict["linear1"].weight  # (N1, K1)
        b1 = self.module_dict["linear1"].bias    # (N1,)
        W2 = self.module_dict["linear2"].weight  # (N2, K2)
        b2 = self.module_dict["linear2"].bias    # (N2,)

        x_contig = x.contiguous()
        W1_contig = W1.contiguous()
        W2_contig = W2.contiguous()

        # Step 1: linear1: x @ W1^T + b1 -> (M, N1)
        buf1 = torch.empty((M, N1), device=x.device, dtype=x.dtype)

        BLOCK_M1 = min(triton.next_power_of_2(M), 64)
        BLOCK_N1 = min(triton.next_power_of_2(N1), 64)
        BLOCK_K1 = min(triton.next_power_of_2(K1), 64)

        grid1 = (triton.cdiv(M, BLOCK_M1), triton.cdiv(N1, BLOCK_N1))
        _gemm_bias_kernel[grid1](
            x_contig, W1_contig, buf1, b1,
            M, N1, K1,
            BLOCK_M=BLOCK_M1, BLOCK_N=BLOCK_N1, BLOCK_K=BLOCK_K1,
        )

        # Step 2: log2(abs(buf1) + 1e-6) -> buf2
        buf2 = torch.empty_like(buf1)
        total_elems = M * N1
        BLOCK_ELEM = 1024
        grid_elem = (triton.cdiv(total_elems, BLOCK_ELEM),)
        _log2_abs_kernel[grid_elem](buf1, buf2, total_elems, BLOCK_SIZE=BLOCK_ELEM)

        # Step 3: linear2: buf2 @ W2^T + b2 -> (M, N2)
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        BLOCK_M2 = min(triton.next_power_of_2(M), 64)
        BLOCK_N2 = min(triton.next_power_of_2(N2), 64)
        BLOCK_K2 = min(triton.next_power_of_2(K2), 64)

        grid2 = (triton.cdiv(M, BLOCK_M2), triton.cdiv(N2, BLOCK_N2))
        _gemm_bias_kernel[grid2](
            buf2, W2_contig, out, b2,
            M, N2, K2,
            BLOCK_M=BLOCK_M2, BLOCK_N=BLOCK_N2, BLOCK_K=BLOCK_K2,
        )

        return out
