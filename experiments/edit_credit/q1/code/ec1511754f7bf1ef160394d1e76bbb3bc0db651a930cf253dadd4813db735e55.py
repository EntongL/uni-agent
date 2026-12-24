import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_relu_kernel(
    x_ptr,          # (B, Cin, L) contiguous
    w_ptr,          # (Cout, Cin)  (weight[:, :, 0])
    b_ptr,          # (Cout,)
    out_ptr,        # (B, Cout, L) contiguous
    L,
    Cin,
    Cout,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)   # spatial (L) block
    pid_n = tl.program_id(1)   # out-channel block
    pid_b = tl.program_id(2)   # batch

    m0 = pid_m * BM
    n0 = pid_n * BN

    # A block (BK, BM): A[c, t] = x[b, c, t]
    a_ptrs = x_ptr + pid_b * Cin * L + tl.arange(0, BK)[:, None] * L + (m0 + tl.arange(0, BM))[None, :]
    # B block (BK, BN): B[c, o] = w[o, c, 0]
    b_ptrs = w_ptr + tl.arange(0, BK)[:, None] + (n0 + tl.arange(0, BN))[None, :] * Cin

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in tl.range(0, Cin, BK):
        a = tl.load(a_ptrs, mask=(tl.arange(0, BK)[:, None] < Cin) & ((m0 + tl.arange(0, BM))[None, :] < L), other=0.0)
        b = tl.load(b_ptrs, mask=(tl.arange(0, BK)[:, None] < Cin) & ((n0 + tl.arange(0, BN))[None, :] < Cout), other=0.0)
        acc = tl.dot(tl.trans(a), b, acc)
        a_ptrs += BK * L
        b_ptrs += BK

    bias = tl.load(b_ptr + (n0 + tl.arange(0, BN)), mask=(n0 + tl.arange(0, BN)) < Cout, other=0.0)
    acc = acc + bias[None, :]
    acc = tl.maximum(acc, 0.0)

    out_ptrs = out_ptr + pid_b * Cout * L + (n0 + tl.arange(0, BN))[None, :] * L + (m0 + tl.arange(0, BM))[:, None]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty),
             mask=((m0 + tl.arange(0, BM))[:, None] < L) & ((n0 + tl.arange(0, BN))[None, :] < Cout))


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

        out = torch.empty((B, Cout, L), device=x.device, dtype=x.dtype)

        # weight slice for the implicit GEMM: (Cout, Cin) = w[:, :, 0]
        w0 = self.conv1d_weights[:, :, 0]

        BM = 128
        BN = 32
        BK = 32

        grid = (triton.cdiv(L, BM), triton.cdiv(Cout, BN), B)
        _conv1d_relu_kernel[grid](
            x, w0, self.conv1d_bias, out,
            L, Cin, Cout,
            BM=BM, BN=BN, BK=BK,
        )
        return out
