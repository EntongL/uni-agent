import torch
import torch.nn as nn
import triton
import triton.language as tl


# 1D convolution (valid region) computed as an explicit Triton kernel.
#   W : (Cout, Cin, K)
#   x : (N, Cin, L)
#   y : (N, Cout, Lp)
#   y[n, oc, m] = bias[oc] + sum_{cin,k} W[oc, cin, k] * x[n, cin, m*stride + k*dilation - pad]
#
# One program handles a (n, oc, m) tile.  The only reduction is over Cin (and,
# inside it, the K taps).  Every register tile has shape (BLOCK_M, BLOCK_CIN) so
# the per-program register footprint stays small regardless of Cin/K.
@triton.jit
def _conv1d_kernel(
    X, W, B, Y,
    N, Cin, Cout, L, Lp,
    stride, dilation, pad,
    HAS_BIAS: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_CIN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_oc = tl.program_id(1)
    pid_n = tl.program_id(2)

    offs_m = tl.arange(0, BLOCK_M)
    offs_cin = tl.arange(0, BLOCK_CIN)
    offs_k = tl.arange(0, K)

    m = pid_m * BLOCK_M + offs_m
    oc = pid_oc * BLOCK_M + offs_m
    valid_m = m < Lp
    valid_oc = oc < Cout

    # X[n, cin, inp] -> (BLOCK_M, BLOCK_CIN)
    x_base = X + pid_n * Cin * L + offs_cin[None, :] * L
    # W[oc, cin, k]  -> (BLOCK_M, BLOCK_CIN, K)
    w_base = W + oc[:, None, None] * Cin * K + offs_cin[None, :, None] * K + offs_k[None, None, :]
    w_mask = valid_oc[:, None, None] & (offs_cin[None, :, None] < Cin)

    acc = tl.zeros((BLOCK_M, BLOCK_CIN), dtype=tl.float32)
    for cin0 in tl.range(0, Cin, BLOCK_CIN):
        cin = cin0 + offs_cin
        cin_ok = cin < Cin
        for k in tl.range(0, K):
            inp = m * stride + k * dilation - pad
            in_ok = (inp >= 0) & (inp < L)
            x_mask = (in_ok & valid_m)[:, None] & cin_ok[None, :]
            xv = tl.load(x_base + inp[:, None], mask=x_mask, other=0.0).to(tl.float32)
            wv = tl.load(w_base, mask=w_mask, other=0.0).to(tl.float32)
            acc += xv * tl.sum(wv, axis=2)

    acc = tl.sum(acc, axis=1)  # reduce Cin -> (BLOCK_M,)

    if HAS_BIAS:
        b = tl.load(B + oc, mask=valid_oc, other=0.0).to(tl.float32)
        acc += b

    y_idx = (pid_n * Cout + oc) * Lp + m
    tl.store(Y + y_idx, acc, mask=valid_m & valid_oc)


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

        BLOCK_M = 32
        BLOCK_CIN = 16
        grid = (triton.cdiv(Lp, BLOCK_M), triton.cdiv(Cout, BLOCK_M), N)

        _conv1d_kernel[grid](
            x, W, B, out,
            N, Cin, Cout, L, Lp,
            stride_, dilation_, pad,
            HAS_BIAS=has_bias,
            K=K,
            BLOCK_M=BLOCK_M, BLOCK_CIN=BLOCK_CIN,
        )
        return out
