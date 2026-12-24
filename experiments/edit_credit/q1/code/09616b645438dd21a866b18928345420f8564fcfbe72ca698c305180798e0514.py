import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_relu_kernel(
    x_ptr,          # (B, Cin, L)
    w_ptr,          # (Cout, Cin, K)
    b_ptr,          # (Cout,)
    out_ptr,        # (B, Cout, L)
    L,
    K,
    KOFF,
    Cin,
    Cout,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_start = pid_m * BM
    n_start = pid_n * BN
    m_idx = m_start + tl.arange(0, BM)
    n_idx = n_start + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k0 in tl.range(0, Cin, BK):
        k_idx = k0 + tl.arange(0, BK)
        # X block: (BK, BM)  -> x[b, c, t]
        x_ptrs = x_ptr + m_idx[None, :] * Cin + k_idx[:, None]
        x_block = tl.load(x_ptrs)  # (BK, BM)
        # W block: (BK, BN)  -> w[o, c, 0]
        w_ptrs = w_ptr + n_idx[None, :] * Cin * K + k_idx[:, None] * K
        w_block = tl.load(w_ptrs)  # (BK, BN)
        acc = tl.dot(tl.trans(x_block), w_block, acc)

    # add bias
    b = tl.load(b_ptr + n_idx)
    acc = acc + b[None, :]
    # ReLU
    acc = tl.maximum(acc, 0.0)

    out_ptrs = out_ptr + m_idx[None, :] * Cout + n_idx[:, None]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv1d = F.conv1d
        self.ge = torch.ge
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.bias_shape = bias_shape
        self.conv1d_weights = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.conv1d_bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, Cin, L = x.shape
        Cout = self.out_channels
        K = self.kernel_size

        out = torch.empty((B, Cout, L), device=x.device, dtype=x.dtype)

        # implicit GEMM: out[b, o, t] = sum_c sum_k w[o, c, k] * x[b, c, t + k - (K-1)//2]
        BM = 128
        BN = 32
        BK = 32

        grid = (triton.cdiv(L, BM), triton.cdiv(Cout, BN))
        _conv1d_relu_kernel[grid](
            x, self.conv1d_weights, self.conv1d_bias, out,
            L, K, K // 2, Cin, Cout,
            BM=BM, BN=BN, BK=BK,
        )
        return out
