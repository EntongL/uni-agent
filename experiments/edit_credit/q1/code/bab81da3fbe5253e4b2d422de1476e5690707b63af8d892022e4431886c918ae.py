import torch
import torch.nn as nn
import triton
import triton.language as tl


# 1D convolution (valid region) computed as an explicit einsum-style Triton kernel.
#   W : (Cout, Cin, K)
#   x : (N, Cin, L)
#   y : (N, Cout, Lp)
#   y[n, oc, m] = bias[oc] + sum_{cin,k} W[oc, cin, k] * x[n, cin, m*stride + k*dilation - pad]
@triton.jit
def _conv1d_kernel(
    X, W, B, Y,
    N, Cin, Cout, K, L, Lp,
    stride, dilation, pad,
    HAS_BIAS: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_w = tl.program_id(1)
    n = pid // BLOCK_N
    oc = pid % BLOCK_N
    oc = oc + pid_w * BM

    offs_m = tl.arange(0, BM)
    m = pid_w * BM + offs_m
    valid_m = m < Lp

    acc = tl.zeros((BM, BK), dtype=tl.float32)
    for k in range(0, K):
        inp = m * stride + (k * dilation) - pad
        in_ok = (inp >= 0) & (inp < L) & valid_m
        for c0 in tl.range(0, Cin, BK):
            c = c0 + tl.arange(0, BK)
            x_ok = in_ok[:, None] & (c[None, :] < Cin)
            xv = tl.load(X + (n * Cin + c[None, :]) * L + inp[:, None],
                         mask=x_ok, other=0.0).to(tl.float32)
            wv = tl.load(W + ((oc + offs_m)[:, None] * Cin + c[None, :]) * K + k)
            acc += xv * wv

    if HAS_BIAS:
        b = tl.load(B + oc + offs_m)
        acc += b[None, :]

    tl.store(Y + (n * Cout + (oc + offs_m)[:, None]) * Lp + m[None, :],
             acc, mask=valid_m[:, None])


def _scalar(v, default):
    """Normalise an nn.Conv1d geometry field (int, 0-d tensor, or (t,) tuple) to a python int."""
    if v is None:
        return int(default)
    if torch.is_tensor(v):
        v = v.item() if v.numel() == 1 else v
    if isinstance(v, (list, tuple)):
        v = v[0]
    return int(v)


class ModelNew(nn.Module):
    # Mirror the reference Model exactly so that ModelNew(*get_init_inputs())
    # builds the same conv1d submodule and therefore the same (Kaiming) weights.
    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias,
        )

    def forward(self, x):
        conv1d = self.conv1d
        W = conv1d.weight.contiguous()
        B = conv1d.bias.contiguous() if conv1d.bias is not None else None
        has_bias = B is not None

        stride_ = _scalar(getattr(conv1d, "stride", self.stride), self.stride)
        dilation_ = _scalar(getattr(conv1d, "dilation", self.dilation), self.dilation)
        pad = _scalar(getattr(conv1d, "padding", self.padding), self.padding)

        Cout, Cin, K = W.shape
        N, Cin2, L = x.shape
        x = x.contiguous()
        Lp = (L + 2 * pad - dilation_ * (K - 1) - 1) // stride_ + 1

        out = torch.empty((N, Cout, Lp), device=x.device, dtype=x.dtype)

        BK = 32
        BM = 64
        BLOCK_N = max(1, triton.cdiv(Cout, BM))
        grid = (N * BLOCK_N, triton.cdiv(Lp, BM))

        _conv1d_kernel[grid](
            x, W, B, out,
            N, Cin, Cout, K, L, Lp,
            stride_, dilation_, pad,
            HAS_BIAS=has_bias,
            BM=BM, BK=BK, BLOCK_N=BLOCK_N,
        )
        return out
