import torch
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, N1, N2,
    BM: tl.constexpr, BC: tl.constexpr, K1: tl.constexpr,
):
    """
    Fused: y1 = softplus(x @ W1^T + b1); out = y1 @ W2^T + b2
    x: (M, K1), W1: (N1, K1), b1: (N1,)
    W2: (N2, N1), b2: (N2,)
    out: (M, N2)
    Loops over N1 in chunks of BC.
    """
    pid_m = tl.program_id(0)
    rm = pid_m * BM + tl.arange(0, BM)
    m_mask = rm < M
    rk = tl.arange(0, K1)
    rn2 = tl.arange(0, 16)
    n2_mask = rn2 < N2

    # Pre-load x: (BM, K1)
    x_tile = tl.load(x_ptr + rm[:, None] * K1 + rk[None, :],
                     mask=m_mask[:, None], other=0.0)  # (BM, K1)

    out_acc = tl.zeros((BM, 16), dtype=x_ptr.dtype.element_ty)

    for i_start in range(0, N1, BC):
        rc = i_start + tl.arange(0, BC)
        # W1_chunk: (BC, K1), W1[i, k] at w1_ptr + i*K1 + k
        w1_c = tl.load(w1_ptr + rc[:, None] * K1 + rk[None, :])  # (BC, K1)
        # b1_chunk: (BC,)
        b1_c = tl.load(b1_ptr + rc)  # (BC,)

        # y1_c[m, c] = sum_k x[m,k] * W1[c,k] + b1[c]
        prod = x_tile[:, :, None] * w1_c[None, :, :]  # (BM, K1, BC)
        y1_c = tl.sum(prod, axis=1)  # (BM, BC)
        y1_c += b1_c[None, :]

        # Softplus
        y1_c = tl.math.log(1.0 + tl.math.exp(y1_c))

        # W2_chunk: (16, BC), W2[j, i] at w2_ptr + j*N1 + i
        w2_c = tl.load(w2_ptr + rn2[:, None] * N1 + rc[None, :],
                       mask=n2_mask[:, None], other=0.0)  # (16, BC)

        # Accumulate: out_acc[m,j] += sum_c y1_c[m,c] * w2_c[j,c]
        prod2 = y1_c[:, None, :] * w2_c[None, :, :]  # (BM, 16, BC)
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
        BM = 16
        BC = 16

        grid = (triton.cdiv(M, BM),)
        _fused_kernel[grid](
            x, self.linear1.weight, self.linear1.bias,
            self.linear2.weight, self.linear2.bias, out,
            M, N1, N2,
            BM=BM, BC=BC, K1=K1,
        )
        return out
