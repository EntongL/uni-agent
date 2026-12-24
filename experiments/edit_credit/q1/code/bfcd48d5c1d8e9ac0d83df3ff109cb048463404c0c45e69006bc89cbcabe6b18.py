import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_kernel(
    x_ptr, w_ptr, out_ptr,
    N, C, H, W, K, OC,
    BLOCK_OC: tl.constexpr,
    C_CONST: tl.constexpr,
):
    # one program per (n, oh, ow); loop over out channels in blocks
    n = tl.program_id(0)
    oh = tl.program_id(1)
    ow = tl.program_id(2)
    for ko in range(0, OC, BLOCK_OC):
        ko_off = ko + tl.arange(0, BLOCK_OC)
        ko_mask = ko_off < OC
        c = tl.arange(0, C_CONST)
        acc = tl.zeros((BLOCK_OC,), dtype=tl.float32)
        for kh in range(0, K):
            for kw in range(0, K):
                ih = oh + kh
                iw = ow + kw
                x_val = tl.load(
                    x_ptr + n * (C * H * W)
                    + c * (H * W)
                    + ih * W
                    + iw,
                    mask=(c < C),
                    other=0.0,
                )
                # weight layout: [OC, C, K, K]
                w_val = tl.load(
                    w_ptr + ko_off * (C * K * K)
                    + c * (K * K)
                    + kh * K
                    + kw,
                    mask=ko_mask[:, None] & (c < C)[None, :],
                    other=0.0,
                )
                acc += tl.sum(w_val * x_val[None, :], axis=1)
        tl.store(
            out_ptr + n * (OC * H * W)
            + ko_off * (H * W)
            + oh * W
            + ow,
            acc,
            mask=ko_mask,
        )


@triton.jit
def _relu_kernel(x_ptr, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < total
    val = tl.load(x_ptr + off, mask=mask, other=0.0)
    val = tl.maximum(val, 0.0)
    tl.store(x_ptr + off, val, mask=mask)


@triton.jit
def _relu_clamp_kernel(x_ptr, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < total
    val = tl.load(x_ptr + off, mask=mask, other=0.0)
    val = tl.maximum(val, 0.0)
    val = tl.minimum(val, 0.5)
    tl.store(x_ptr + off, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.layer_config = layer_config
        # Build the same nn.Conv2d layers so weights match the reference via
        # identical RNG consumption order.
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding))
        for i in range(layer_config[0]):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size, stride=1, padding=padding))
        self.convs = nn.ModuleList(layers)

    def _conv(self, x, conv, out_h, out_w):
        # x is already padded (H = out_h + K - 1)
        N, C, H, W = x.shape
        K = self.kernel_size
        OC = conv.out_channels
        out = torch.empty((N, OC, out_h, out_w), device=x.device, dtype=torch.float32)
        BLOCK_OC = 16
        grid = (N, out_h, out_w)
        _conv2d_kernel[grid](
            x, conv.weight, out,
            N, C, H, W, K, OC,
            BLOCK_OC=BLOCK_OC,
            C_CONST=C,
        )
        return out

    def forward(self, x):
        x = x.contiguous()
        K = self.kernel_size
        pad = self.padding
        conv0 = self.convs[0]
        out_h = (x.shape[2] + 2 * pad - K) // self.stride + 1
        out_w = (x.shape[3] + 2 * pad - K) // self.stride + 1
        xp = torch.nn.functional.pad(x, (pad, pad, pad, pad))
        x = self._conv(xp, conv0, out_h, out_w)
        total = x.numel()
        BLOCK = 1024
        grid = ((total + BLOCK - 1) // BLOCK,)
        _relu_kernel[grid](x, total, BLOCK=BLOCK)
        h, w = out_h, out_w
        for i in range(1, len(self.convs)):
            conv = self.convs[i]
            xp = torch.nn.functional.pad(x, (pad, pad, pad, pad))
            x = self._conv(xp, conv, h, w)
            _relu_kernel[grid](x, total, BLOCK=BLOCK)
        _relu_clamp_kernel[grid](x, total, BLOCK=BLOCK)
        return x
