import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, N1, K1, N2,
    BM: tl.constexpr,
):
    # x: (M, K1), w1: (N1, K1), b1: (N1,)
    # w2: (N2, N1), b2: (N2,)
    # hidden = x @ w1.T + b1   -> (M, N1)
    # out = hidden @ w2.T + b2 -> (M, N2)
    pid = tl.program_id(0)
    m_start = pid * BM
    m_off = m_start + tl.arange(0, BM)
    m_mask = m_off < M

    # Load full x block: (BM, K1)  -- K1=128 fits in one tile
    x = tl.load(x_ptr + m_off[:, None] * K1 + tl.arange(0, K1)[None, :],
                mask=m_mask[:, None], other=0.0)

    # hidden = x @ w1.T + b1  -> (BM, N1)
    # w1 is (N1, K1)
    w1 = tl.load(w1_ptr + tl.arange(0, N1)[:, None] * K1 + tl.arange(0, K1)[None, :])
    hidden = tl.dot(x, tl.trans(w1))
    b1 = tl.load(b1_ptr + tl.arange(0, N1))
    hidden = hidden + b1[None, :]

    # out = hidden @ w2.T + b2 -> (BM, N2)
    # w2 is (N2, N1)
    w2 = tl.load(w2_ptr + tl.arange(0, N2)[:, None] * N1 + tl.arange(0, N1)[None, :])
    out = tl.dot(hidden, tl.trans(w2))
    b2 = tl.load(b2_ptr + tl.arange(0, N2))
    out = out + b2[None, :]

    tl.store(out_ptr + m_off[:, None] * N2 + tl.arange(0, N2)[None, :], out,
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

        BM = 64
        grid = (M // BM,)
        _fused_linear_kernel[grid](
            x, self.weight1, self.bias1, self.weight2, self.bias2, out,
            M, N1, K1, N2,
            BM=BM,
        )
        return out
