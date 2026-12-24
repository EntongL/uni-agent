import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M,
    BM: tl.constexpr, N1: tl.constexpr, K1: tl.constexpr, N2: tl.constexpr,
    BN2: tl.constexpr,
):
    # x: (M, K1), w1: (N1, K1), b1: (N1,)
    # w2: (N2, N1), b2: (N2,)
    # hidden[m, n1] = sum_k x[m, k] * w1[n1, k] + b1[n1]
    # out[m, n2] = sum_n1 hidden[m, n1] * w2[n2, n1] + b2[n2]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_start = pid_m * BM
    m_off = m_start + tl.arange(0, BM)
    m_mask = m_off < M

    # Compute hidden for this m-block: (BM, N1)
    # hidden[m, n1] = sum_k x[m, k] * w1[n1, k] + b1[n1]
    # Load x: (BM, K1)
    x = tl.load(x_ptr + m_off[:, None] * K1 + tl.arange(0, K1)[None, :],
                mask=m_mask[:, None], other=0.0)
    # Load w1: (N1, K1)
    w1 = tl.load(w1_ptr + tl.arange(0, N1)[:, None] * K1 + tl.arange(0, K1)[None, :])
    # hidden = x @ w1^T: (BM, K1) @ (K1, N1) -> (BM, N1)
    # Do element-wise: hidden[m, n1] = sum_k x[m,k] * w1[n1,k]
    # Use broadcasting: x[:, :, None] * w1[None, :, :] won't work directly
    # Instead: sum over K1 axis
    # x is (BM, K1), w1 is (N1, K1)
    # We need (BM, N1) = sum_k x[m,k] * w1[n1,k]
    # = einsum('mk,nk->mn')
    # Do it as: (BM, K1, 1) * (1, K1, N1) -> sum over K1
    # But that's (BM, K1, N1) which is too big
    # Instead loop over K1 in chunks
    BK: tl.constexpr = 32
    hidden = tl.zeros((BM, N1), dtype=tl.float32)
    for k0 in range(0, K1, BK):
        k_off = k0 + tl.arange(0, BK)
        x_chunk = tl.load(x_ptr + m_off[:, None] * K1 + k_off[None, :],
                          mask=m_mask[:, None], other=0.0)  # (BM, BK)
        w1_chunk = tl.load(w1_ptr + tl.arange(0, N1)[:, None] * K1 + k_off[None, :])  # (N1, BK)
        # hidden += x_chunk @ w1_chunk^T  -> (BM, BK) @ (BK, N1) -> (BM, N1)
        hidden += tl.dot(x_chunk, tl.trans(w1_chunk))
    b1 = tl.load(b1_ptr + tl.arange(0, N1))
    hidden = hidden + b1[None, :]

    # out[m, n2] = sum_n1 hidden[m, n1] * w2[n2, n1] + b2[n2]
    n2_start = pid_n * BN2
    n2_off = n2_start + tl.arange(0, BN2)
    # Load w2 tile: (BN2, N1)
    w2_tile = tl.load(w2_ptr + n2_off[:, None] * N1 + tl.arange(0, N1)[None, :])
    # out = hidden @ w2_tile^T: (BM, N1) @ (N1, BN2) -> (BM, BN2)
    out_tile = tl.dot(hidden, tl.trans(w2_tile))
    b2_tile = tl.load(b2_ptr + n2_off)
    out_tile = out_tile + b2_tile[None, :]

    tl.store(out_ptr + m_off[:, None] * N2 + n2_off[None, :], out_tile,
             mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K1 = x.shape[1]
        N1 = self.weight1.shape[0]
        N2 = self.weight2.shape[0]
        out = torch.empty((M, N2), device=x.device, dtype=torch.float32)

        BM = 32
        BN2 = 64
        grid = (M // BM, N2 // BN2)
        _fused_linear_kernel[grid](
            x, self.weight1, self.bias1, self.weight2, self.bias2, out,
            M,
            BM=BM, N1=N1, K1=K1, N2=N2, BN2=BN2,
        )
        return out
