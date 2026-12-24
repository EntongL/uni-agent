import torch
import triton
import triton.language as tl


def _next_pow2(n):
    """Return smallest power of 2 >= n, at least 1."""
    if n <= 1:
        return 1
    p = 1
    while p < n:
        p <<= 1
    return p


@triton.jit
def _fused_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, N1, N2,
    K1,
    BM: tl.constexpr, BK: tl.constexpr, BC: tl.constexpr, BN2: tl.constexpr,
):
    """
    Fused: y1 = softplus(x @ W1^T + b1); out = y1 @ W2^T + b2
    x: (M, K1), W1: (N1, K1), b1: (N1,)
    W2: (N2, N1), b2: (N2,)
    out: (M, N2)
    W1[c, k] at w1_ptr + c*K1 + k   (c in [0,N1), k in [0,K1))
    W2[j, i] at w2_ptr + j*N1 + i   (j in [0,N2), i in [0,N1))
    """
    pid_m = tl.program_id(0)
    rm = pid_m * BM + tl.arange(0, BM)
    m_mask = rm < M
    rk = tl.arange(0, BK)
    k_mask = rk < K1
    rn2 = tl.arange(0, BN2)
    n2_mask = rn2 < N2

    # Pre-load x: (BM, BK) with mask on m and k.  x[m, k] at x_ptr + m*K1 + k
    x_tile = tl.load(x_ptr + rm[:, None] * K1 + rk[None, :],
                     mask=m_mask[:, None] & k_mask[None, :], other=0.0)  # (BM, BK)

    out_acc = tl.zeros((BM, BN2), dtype=x_ptr.dtype.element_ty)

    for i_start in range(0, N1, BC):
        rc = i_start + tl.arange(0, BC)
        # Load W1 transposed: w1T[k, c] = W1[c, k] at w1_ptr + c*K1 + k
        # pointer shape (BK, BC):  w1_ptr + rc[None,:]*K1 + rk[:,None]
        w1T = tl.load(w1_ptr + rc[None, :] * K1 + rk[:, None],
                      mask=k_mask[:, None], other=0.0)  # (BK, BC)
        # b1_chunk: (BC,)
        b1_c = tl.load(b1_ptr + rc)  # (BC,)

        # y1_c[m, c] = sum_k x[m,k] * W1[c,k] + b1[c] = sum_k x_tile[m,k] * w1T[k,c] + b1_c[c]
        # x_tile: (BM, BK), w1T: (BK, BC)
        # prod[m, k, c] = x_tile[m, k] * w1T[k, c]
        prod = x_tile[:, :, None] * w1T[None, :, :]  # (BM, BK, BC)
        y1_c = tl.sum(prod, axis=1)  # (BM, BC)
        y1_c += b1_c[None, :]

        # Softplus (numerically stable): softplus(z) = max(z,0) + log(1 + exp(-|z|))
        y1c_pos = tl.maximum(y1_c, 0.0)
        y1_c = y1c_pos + tl.math.log(1.0 + tl.math.exp(-tl.abs(y1_c)))

        # W2_chunk: (BN2, BC), W2[j, i] at w2_ptr + j*N1 + i
        w2_c = tl.load(w2_ptr + rn2[:, None] * N1 + rc[None, :],
                       mask=n2_mask[:, None], other=0.0)  # (BN2, BC)

        # out_acc[m,j] += sum_c y1_c[m,c] * w2_c[j,c]
        # y1_c: (BM, BC), w2_c: (BN2, BC)
        prod2 = y1_c[:, None, :] * w2_c[None, :, :]  # (BM, BN2, BC)
        out_acc += tl.sum(prod2, axis=2)

    # Add b2
    b2 = tl.load(b2_ptr + rn2, mask=n2_mask, other=0.0)
    out_acc += b2[None, :]

    # Store
    out_ptrs = out_ptr + rm[:, None] * N2 + rn2[None, :]
    tl.store(out_ptrs, out_acc, mask=m_mask[:, None] & n2_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.linear1 = torch.nn.Linear(input_size, hidden_size)
        self.linear2 = torch.nn.Linear(hidden_size, output_size)

    def forward(self, x):
        M = x.shape[0]
        K1 = self.input_size
        N1 = self.hidden_size
        N2 = self.output_size

        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        # Power-of-2 block sizes
        BM = 16
        BK = _next_pow2(K1)
        BC = 16
        BN2 = _next_pow2(N2)

        grid = (triton.cdiv(M, BM),)
        _fused_kernel[grid](
            x, self.linear1.weight, self.linear1.bias,
            self.linear2.weight, self.linear2.bias, out,
            M, N1, N2,
            K1,
            BM=BM, BK=BK, BC=BC, BN2=BN2,
        )
        return out
