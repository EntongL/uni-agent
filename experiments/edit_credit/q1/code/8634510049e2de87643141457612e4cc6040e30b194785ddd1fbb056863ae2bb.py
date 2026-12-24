import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_fwd(
    Xp, Wp, Bp, Op,
    C, K, O, W_in, W_out,
    S: tl.constexpr,
    P: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_O: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_o = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)

    m_ok = offs_m < W_out
    o_ok = offs_o < O
    in_base = offs_m * S - P  # input position for tap k=0

    # Accumulate taps (k) first, then channels (c), then bias: matches torch conv order.
    acc = tl.zeros((BLOCK_M, BLOCK_O), dtype=Xp.dtype.element_ty)
    for c in range(0, C):
        for k in range(0, K):
            pos = in_base + k * D
            in_mask = (pos >= 0) & (pos < W_in) & m_ok
            xm = tl.load(Xp + ((pid_n * C + c) * W_in) + pos, mask=in_mask, other=0.0)
            wm = tl.load(Wp + (offs_o * C + c) * K + k, mask=o_ok, other=0.0)
            acc += xm[:, None] * wm[None, :]

    if HAS_BIAS:
        b = tl.load(Bp + offs_o, mask=o_ok, other=0.0)
        acc += b[None, :]

    o_ptrs = Op + ((pid_n * O + offs_o[None, :]) * W_out) + offs_m[:, None]
    omask = m_ok[:, None] & o_ok[None, :]
    tl.store(o_ptrs, acc, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.has_bias = bias

        conv = nn.Conv1d(in_channels, out_channels, kernel_size,
                         stride=stride, padding=padding, dilation=dilation, bias=bias)
        self.weight = conv.weight
        self.bias = conv.bias if bias else None

    def forward(self, x):
        N, C, W_in = x.shape
        O = self.out_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding
        D = self.dilation
        W_out = (W_in + 2 * P - D * (K - 1) - 1) // S + 1

        out = torch.empty((N, O, W_out), device=x.device, dtype=x.dtype)

        BLOCK_M = 32
        BLOCK_O = 32
        BLOCK_K = K

        grid = (triton.cdiv(W_out, BLOCK_M), N, triton.cdiv(O, BLOCK_O))
        _conv1d_fwd[grid](x, self.weight, self.bias, out,
                          C, K, O, W_in, W_out,
                          S=S, P=P, D=D,
                          BLOCK_M=BLOCK_M, BLOCK_O=BLOCK_O, BLOCK_K=BLOCK_K,
                          HAS_BIAS=self.has_bias)
        return out
