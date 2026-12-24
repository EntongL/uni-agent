import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_kernel(X, W, CBias, OBias, Out,
                            B, C, L, O,
                            K: tl.constexpr, BLOCK_L: tl.constexpr):
    o = tl.program_id(0)
    b = tl.program_id(1)
    l0 = tl.program_id(2)
    l = l0 * BLOCK_L + tl.arange(0, BLOCK_L)
    lmask = l < L - K + 1

    # Full fp32 computation of softplus -> conv1d -> + bias.
    # Accumulate in fp32 (no fp16 intermediate rounding) so the final
    # fp32 add matches the reference bit-for-bit; a single fp16 cast at
    # the end then reproduces the reference's fp16 output rounding.
    acc = tl.zeros((BLOCK_L,), dtype=tl.float32)
    for k in tl.range(K):
        for c in tl.range(C):
            xoff = (b * C + c) * L + (l + k)
            xmask = lmask & (l + k < L)
            x = tl.load(X + xoff, mask=xmask, other=0.0).to(tl.float32)
            # softplus(x) = log(1 + exp(x)), threshold 20
            sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
            wv = tl.load(W + o * C * K + c * K + k).to(tl.float32)
            acc += sp * wv

    cb = tl.load(CBias + o).to(tl.float32)
    ob = tl.load(OBias + o).to(tl.float32)
    res = (acc + cb + ob).to(tl.float16)
    outoff = ((b * O + o) * (L - K + 1)) + l
    tl.store(Out + outoff, res, mask=lmask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.softplus = nn.Softplus()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        B, C, L = x.shape
        O = self.out_channels
        K = self.kernel_size
        Lout = L - K + 1
        dev = x.device

        out = torch.empty((B, O, Lout), device=dev, dtype=torch.float16)
        BLOCK_L = 64
        _softplus_conv1d_kernel[(O, B, triton.cdiv(Lout, BLOCK_L))](
            x, self.conv1d.weight, self.conv1d.bias, self.bias, out,
            B, C, L, O, K, BLOCK_L=BLOCK_L)

        return out
