import torch
import triton
import triton.language as tl


@triton.jit
def _k1_fused_gemm_softplus(
    x_ptr, w1_ptr, b1_ptr, h_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, KP: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, KP)
    mask_m = rm < M
    mask_n = rn < N
    mask_k = rk < K
    # x is (M, K), load as (BM, KP)
    x_ptrs = x_ptr + rm[:, None] * K + rk[None, :]
    x_tile = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)  # (BM, KP)
    # w1 is (N, K), load as (BN, KP)
    w1_ptrs = w1_ptr + rn[:, None] * K + rk[None, :]
    w1_tile = tl.load(w1_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0)  # (BN, KP)
    # acc[m,n] = sum_kp x[m,kp]*w1[n,kp]
    # x_tile (BM, KP) -> (BM, 1, KP)
    # w1_tile (BN, KP) -> (1, BN, KP)
    # product (BM, BN, KP), sum over axis 2
    acc = tl.sum(x_tile[:, None, :] * w1_tile[None, :, :], axis=2)  # (BM, BN)
    # Add bias
    b1_val = tl.load(b1_ptr + rn, mask=mask_n, other=0.0)
    acc += b1_val[None, :]
    # Softplus: log(1 + exp(x))
    acc = tl.math.log(1.0 + tl.math.exp(acc))
    # Store h (M, N)
    h_ptrs = h_ptr + rm[:, None] * N + rn[None, :]
    tl.store(h_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _k2_gemm_bias(
    h_ptr, w2_ptr, b2_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mask_m = rm < M
    mask_n = rn < N
    acc = tl.zeros((BM, BN), dtype=h_ptr.dtype.element_ty)
    for k_start in range(0, K, BK):
        rk = k_start + tl.arange(0, BK)
        mask_k = rk < K
        h_ptrs = h_ptr + rm[:, None] * K + rk[None, :]
        h_tile = tl.load(h_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)  # (BM, BK)
        w2_ptrs = w2_ptr + rn[:, None] * K + rk[None, :]
        w2_tile = tl.load(w2_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0)  # (BN, BK)
        # acc[m,n] += sum_bk h[m,bk]*w2[n,bk]
        acc += tl.sum(h_tile[:, None, :] * w2_tile[None, :, :], axis=2)  # (BM, BN)
    b2_val = tl.load(b2_ptr + rn, mask=mask_n, other=0.0)
    acc += b2_val[None, :]
    out_ptrs = out_ptr + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = torch.nn.Linear(input_size, hidden_size)
        self.linear2 = torch.nn.Linear(hidden_size, output_size)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

    def forward(self, x):
        M = x.shape[0]
        K1 = self.input_size
        N1 = self.hidden_size
        K2 = self.hidden_size
        N2 = self.output_size
        dev = x.device
        dtype = x.dtype

        h = torch.empty((M, N1), device=dev, dtype=dtype)
        out = torch.empty((M, N2), device=dev, dtype=dtype)

        # Kernel 1: fused GEMM1 + softplus
        BM1 = triton.next_power_of_2(max(M, 2))
        BN1 = triton.next_power_of_2(max(N1, 2))
        KP1 = triton.next_power_of_2(K1)
        grid1 = (triton.cdiv(M, BM1), triton.cdiv(N1, BN1))
        _k1_fused_gemm_softplus[grid1](
            x, self.linear1.weight, self.linear1.bias, h,
            M, N1, K1,
            BM=BM1, BN=BN1, KP=KP1,
        )

        # Kernel 2: GEMM2 + bias
        BM2 = triton.next_power_of_2(max(M, 2))
        BN2 = triton.next_power_of_2(max(N2, 2))
        BK2 = 16
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(N2, BN2))
        _k2_gemm_bias[grid2](
            h, self.linear2.weight, self.linear2.bias, out,
            M, N2, K2,
            BM=BM2, BN=BN2, BK=BK2,
        )
        return out
