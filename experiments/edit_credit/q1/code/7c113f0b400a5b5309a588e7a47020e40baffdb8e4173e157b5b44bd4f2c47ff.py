import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M: tl.constexpr, K1: tl.constexpr, N1: tl.constexpr, N2: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # out = (x @ w1.T + b1) @ w2.T + b2
    # x: (M, K1), w1: (N1, K1), b1: (N1,)
    # w2: (N2, N1), b2: (N2,), out: (M, N2)
    # M=64, K1=128, N1=256, N2=512
    # BM=64, BN=128, BK=32
    # grid = (N2 // BN,) = (4,)

    pid_n = tl.program_id(0)
    m_idx = tl.arange(0, BM)
    n_start = pid_n * BN
    n_idx = n_start + tl.arange(0, BN)

    # Step 1: Compute hidden = x @ w1.T + b1
    # hidden: (BM, N1) = (64, 256)
    # x: (BM, K1) = (64, 128), w1: (N1, K1) = (256, 128)
    # hidden[m, n] = sum_k x[m, k] * w1[n, k]
    # Use dot with ieee precision for full FP32
    x_block = tl.load(x_ptr + m_idx[:, None] * K1 + tl.arange(0, K1)[None, :])
    w1_block = tl.load(w1_ptr + tl.arange(0, N1)[:, None] * K1 + tl.arange(0, K1)[None, :])
    hidden = tl.dot(x_block, tl.trans(w1_block), input_precision="ieee")

    # Add bias1
    b1_vals = tl.load(b1_ptr + tl.arange(0, N1))
    hidden += b1_vals

    # Step 2: Compute out_tile = hidden @ w2_tile.T + b2
    # out_tile: (BM, BN) = (64, 128)
    # hidden: (BM, N1) = (64, 256), w2_tile: (BN, N1) = (128, 256)
    # out[m, n] = sum_j hidden[m, j] * w2[n, j]
    w2_tile = tl.load(w2_ptr + n_idx[:, None] * N1 + tl.arange(0, N1)[None, :])
    out_acc = tl.dot(hidden, tl.trans(w2_tile), input_precision="ieee")

    # Add bias2
    b2_vals = tl.load(b2_ptr + n_idx)
    out_acc += b2_vals

    tl.store(out_ptr + m_idx[:, None] * N2 + n_idx[None, :], out_acc)


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))

    def forward(self, x):
        M = x.shape[0]
        N1 = self.hidden_features
        K1 = self.input_features
        N2 = self.output_features

        out = torch.empty((M, N2), device=x.device, dtype=torch.float32)

        BM, BN, BK = 64, 128, 32
        grid = (N2 // BN,)
        _fused_linear_kernel[grid](
            x, self.weight1, self.bias1, self.weight2, self.bias2, out,
            M=M, K1=K1, N1=N1, N2=N2,
            BM=BM, BN=BN, BK=BK,
        )

        return out
