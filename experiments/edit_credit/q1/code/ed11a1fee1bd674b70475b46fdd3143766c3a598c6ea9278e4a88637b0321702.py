import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_max_kernel(
    X,            # [B, C_in, W] contiguous
    Wgt,          # [C_out, C_in, K] contiguous
    BiasConv,     # [C_out]
    MaxBias,      # [C_out, 1]
    Out,          # [B, C_out, W]
    C_in,
    W,
    C_out,
    BLOCK_W: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_og = tl.program_id(1)

    o = pid_og // BLOCK_OUT
    w_start = (pid_og % BLOCK_OUT) * BLOCK_W

    offs_w = w_start + tl.arange(0, BLOCK_W)
    offs_ci = tl.arange(0, C_in)
    offs_k = tl.arange(0, 3)

    valid_w = offs_w < W
    x_base = X + pid_b * C_in * W
    # x tile [3, C_in, BLOCK_W]  (x[k, ci, w])
    x_ptr = x_base + offs_k[:, None, None] * C_in * W \
        + offs_ci[None, :, None] * W \
        + offs_w[None, None, :]
    mask_x = valid_w[None, None, :]
    x = tl.load(x_ptr, mask=mask_x, other=0.0)

    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for ci in tl.static_range(C_in):
        for k in tl.static_range(3):
            wt = tl.load(Wgt + o * C_in * 3 + ci * 3 + k)
            xt = tl.sum(x[k, ci, :], axis=1)
            acc += wt * xt

    cb = tl.load(BiasConv + o)
    mb = tl.load(MaxBias + o)
    y = acc + cb
    y = tl.maximum(y, mb)
    y = y.to(Out.dtype.element_ty)

    out_ptr = Out + (pid_b * C_out + o) * W + offs_w
    tl.store(out_ptr, y, mask=valid_w)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.C_in = in_channels
        self.C_out = out_channels
        self.K = kernel_size
        self.pad = self.conv.padding[0]
        self.stride = self.conv.stride[0]
        self.dilation = self.conv.dilation[0]
        self.groups = self.conv.groups

    def forward(self, x):
        B, C_in, W = x.shape
        C_out = self.C_out
        K = self.K
        pad = self.pad
        stride = self.stride
        dilation = self.dilation
        groups = self.groups

        x = x.contiguous()
        w = self.conv.weight.contiguous()
        cb = self.conv.bias.contiguous()
        mb = self.bias.contiguous()

        out = torch.empty((B, C_out, W), device=x.device, dtype=x.dtype)

        BLOCK_W = 64
        BLOCK_OUT = 8
        n_og = C_out * ((W + BLOCK_W - 1) // BLOCK_W)
        grid = (B, n_og)
        _conv1d_max_kernel[grid](
            x, w, cb, mb, out,
            C_in, W, C_out,
            BLOCK_W=BLOCK_W,
            BLOCK_OUT=BLOCK_OUT,
        )
        return out
