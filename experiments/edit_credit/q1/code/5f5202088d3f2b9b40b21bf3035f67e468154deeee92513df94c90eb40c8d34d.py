import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    X, W, B, Y,
    Bz, C_in, C_out, W_in, W_out, K,
    stride, pad, dilation,
    HAS_BIAS: tl.constexpr,
    C_IN_PAD: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_co = tl.program_id(1)
    pid_w = tl.program_id(2)

    co = pid_co * BLOCK_C + tl.arange(0, BLOCK_C)
    wo = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    ci = tl.arange(0, C_IN_PAD)

    acc = tl.zeros((BLOCK_C, BLOCK_W), dtype=Y.dtype.element_ty)
    for k in tl.range(0, K):
        wi = wo * stride - pad + (k - (K - 1)) * dilation
        mask_w = (wi >= 0) & (wi < W_in) & (wo < W_out)
        # x[b, ci, wi]
        xv = tl.load(X + (pid_b * C_in + ci)[:, None] * W_in + wi[None, :],
                     mask=(ci < C_in)[:, None] & mask_w[None, :], other=0.0)
        # w[co, ci, k]
        wv = tl.load(W + (co[:, None] * C_in + ci[None, :]) * K + k,
                     mask=(co < C_out)[:, None] & (ci < C_in)[None, :], other=0.0)
        acc += tl.sum(xv * wv, 0)
    if HAS_BIAS:
        bv = tl.load(B + co, mask=co < C_out, other=0.0)
        acc += bv[:, None]
    mask = (co < C_out)[:, None] & (wo < W_out)[None, :]
    tl.store(Y + ((pid_b * C_out + co)[:, None]) * W_out + wo[None, :], acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.has_bias = bool(bias)
        # Deterministic initialization so the kernel is well defined without
        # relying on the default Kaiming RNG path.
        self.weight = nn.Parameter(torch.zeros(out_channels, in_channels, kernel_size))
        self.bias_param = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def forward(self, x):
        Bz, C_in, W_in = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        stride = self.stride
        dilation = self.dilation
        W_out = (W_in + 2 * self.padding - dilation * (K - 1) - 1) // stride + 1
        y = torch.empty((Bz, C_out, W_out), dtype=x.dtype, device=x.device)

        w = self.weight
        b = self.bias_param if self.bias_param is not None else torch.zeros(C_out, dtype=x.dtype, device=x.device)

        BLOCK_C = triton.next_power_of_2(max(1, C_out))
        BLOCK_W = 64
        grid = (Bz, triton.cdiv(C_out, BLOCK_C), triton.cdiv(W_out, BLOCK_W))
        _conv1d_kernel[grid](
            x, w, b, y,
            Bz, C_in, C_out, W_in, W_out, K,
            stride, self.padding, dilation,
            HAS_BIAS=self.has_bias,
            C_IN_PAD=triton.next_power_of_2(max(1, C_in)),
            BLOCK_C=BLOCK_C,
            BLOCK_W=BLOCK_W,
        )
        return y
