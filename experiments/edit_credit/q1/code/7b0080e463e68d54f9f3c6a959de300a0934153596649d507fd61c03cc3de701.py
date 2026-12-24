import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_kernel(X, Out, M, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < M
    x = tl.load(X + row * M + cols, mask=mask)  # fp32
    y = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    tl.store(Out + row * M + cols, y, mask=mask)


@triton.jit
def _conv1d_kernel(X, W, CBias, OBias, Out,
                   B, C, L, O,
                   K, BLOCK_L: tl.constexpr):
    o = tl.program_id(0)
    b = tl.program_id(1)
    l0 = tl.program_id(2)
    l = l0 * BLOCK_L + tl.arange(0, BLOCK_L)
    lmask = l < L - K + 1

    acc = tl.zeros((BLOCK_L,), dtype=tl.float32)
    for k in tl.range(K):
        for c in tl.range(C):
            xoff = (b * C + c) * L + (l + k)
            xmask = lmask & (l + k < L)
            xv = tl.load(X + xoff, mask=xmask, other=0.0)  # fp32
            wv = tl.load(W + o * C * K + c * K + k)        # fp32
            acc += xv * wv

    cb = tl.load(CBias + o)
    ob = tl.load(OBias + o)
    res = (acc + cb + ob).to(tl.bfloat16)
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

        # Step 1: softplus elementwise (fp32) -> xsp (B, C, L)
        xsp = torch.empty((B, C, L), device=dev, dtype=torch.float32)
        BLOCK_S = 256
        _softplus_kernel[(B * C, triton.cdiv(L, BLOCK_S))](x, xsp, L, BLOCK_SIZE=BLOCK_S)

        # Step 2: conv1d (fp32 math) -> out (B, O, Lout) bf16
        out = torch.empty((B, O, Lout), device=dev, dtype=torch.bfloat16)
        BLOCK_L = 32
        _conv1d_kernel[(O, B, triton.cdiv(Lout, BLOCK_L))](
            xsp, self.conv1d.weight, self.conv1d.bias, self.bias, out,
            B, C, L, O, K, BLOCK_L=BLOCK_L)

        return out
