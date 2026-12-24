import torch
import triton
import triton.language as tl


@triton.jit
def _fused_softplus_double_gemm(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, N1, K1, N2, K2,
    BM: tl.constexpr, BN1: tl.constexpr, KP1: tl.constexpr,
    BN2: tl.constexpr, BK2: tl.constexpr,
):
    # Single program computes everything
    # Step 1: h[m,n1] = softplus(sum_k1 x[m,k1]*w1[n1,k1] + b1[n1])
    # Step 2: out[m,n2] = sum_k2 h[m,k2]*w2[n2,k2] + b2[n2]

    rm = tl.arange(0, BM)
    rn1 = tl.arange(0, BN1)
    rk1 = tl.arange(0, KP1)
    rn2 = tl.arange(0, BN2)
    rk2 = tl.arange(0, BK2)

    mask_m = rm < M
    mask_n1 = rn1 < N1
    mask_k1 = rk1 < K1
    mask_n2 = rn2 < N2

    # Load x (M, K1) as (BM, KP1)
    x_ptrs = x_ptr + rm[:, None] * K1 + rk1[None, :]
    x_tile = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k1[None, :], other=0.0)  # (BM, KP1)

    # Load w1 (N1, K1) as (BN1, KP1)
    w1_ptrs = w1_ptr + rn1[:, None] * K1 + rk1[None, :]
    w1_tile = tl.load(w1_ptrs, mask=mask_n1[:, None] & mask_k1[None, :], other=0.0)  # (BN1, KP1)

    # Compute h = x @ w1^T + b1, then softplus
    # h[m, n1] = sum_k1 x[m,k1] * w1[n1,k1] + b1[n1]
    h = tl.sum(x_tile[:, None, :] * w1_tile[None, :, :], axis=2)  # (BM, BN1)
    b1_val = tl.load(b1_ptr + rn1, mask=mask_n1, other=0.0)
    h += b1_val[None, :]
    h = tl.math.log(1.0 + tl.math.exp(h))  # softplus, (BM, BN1)

    # Step 2: out[m, n2] = sum_k2 h[m,k2] * w2[n2,k2] + b2[n2]
    # K2 = N1 = 64, BK2 = 64 (one iteration)
    # h is (BM, BN1) where BN1=K2=64
    # w2 is (N2, K2), load as (BN2, BK2)
    w2_ptrs = w2_ptr + rn2[:, None] * K2 + rk2[None, :]
    w2_tile = tl.load(w2_ptrs, mask=mask_n2[:, None] & (rk2 < K2)[None, :], other=0.0)  # (BN2, BK2)

    # out[m,n2] = sum_k2 h[m,k2] * w2[n2,k2]
    # h (BM, BN1=K2), w2_tile (BN2, BK2=K2)
    # h[:, None, :] is (BM, 1, BK2), w2_tile[None, :, :] is (1, BN2, BK2)
    out_acc = tl.sum(h[:, None, :] * w2_tile[None, :, :], axis=2)  # (BM, BN2)

    # Add bias
    b2_val = tl.load(b2_ptr + rn2, mask=mask_n2, other=0.0)
    out_acc += b2_val[None, :]

    # Store out (M, N2)
    out_ptrs = out_ptr + rm[:, None] * N2 + rn2[None, :]
    tl.store(out_ptrs, out_acc, mask=mask_m[:, None] & mask_n2[None, :])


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

        out = torch.empty((M, N2), device=dev, dtype=dtype)

        BM = triton.next_power_of_2(M)
        BN1 = triton.next_power_of_2(N1)
        KP1 = triton.next_power_of_2(K1)
        BN2 = triton.next_power_of_2(N2)
        BK2 = triton.next_power_of_2(K2)

        grid = (1,)
        _fused_softplus_double_gemm[grid](
            x, self.linear1.weight, self.linear1.bias,
            self.linear2.weight, self.linear2.bias, out,
            M, N1, K1, N2, K2,
            BM=BM, BN1=BN1, KP1=KP1,
            BN2=BN2, BK2=BK2,
        )
        return out
