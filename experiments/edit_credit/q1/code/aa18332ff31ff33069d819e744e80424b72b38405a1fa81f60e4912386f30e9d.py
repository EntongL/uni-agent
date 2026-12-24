import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_relu_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    batch, in_ch, out_ch, in_h, in_w, out_h, out_w,
    stride, pad,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
    KSIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one output tile of BLOCK_H x BLOCK_W for one (n, oc)
    # grid: (batch * out_ch * (out_h/BLOCK_H) * (out_w/BLOCK_W))
    tiles_per_row = out_w // BLOCK_W
    tiles_per_img = (out_h // BLOCK_H) * tiles_per_row
    n = pid // (out_ch * tiles_per_img)
    rem = pid % (out_ch * tiles_per_img)
    oc = rem // tiles_per_img
    tile_idx = rem % tiles_per_img
    ty = tile_idx // tiles_per_row
    tx = tile_idx % tiles_per_row

    oy0 = ty * BLOCK_H
    ox0 = tx * BLOCK_W

    # output tile coords
    oy = oy0 + tl.arange(0, BLOCK_H)
    ox = ox0 + tl.arange(0, BLOCK_W)

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
    for ic in range(in_ch):
        for ky in tl.range(0, KSIZE):
            for kx in tl.range(0, KSIZE):
                # input coords
                iy = oy + (ky * stride) - pad
                ix = ox + (kx * stride) - pad
                # load input tile
                x_val = tl.load(
                    x_ptr + (n * in_ch + ic) * in_h * in_w + iy[:, None] * in_w + ix[None, :],
                    mask=((iy >= 0) & (iy < in_h))[:, None] & ((ix >= 0) & (ix < in_w))[None, :],
                    other=0.0,
                )
                # load weight [ky, kx, ic, oc]
                w_val = tl.load(weight_ptr + ((ky * KSIZE + kx) * in_ch + ic) * out_ch + oc)
                acc += x_val * w_val

    bias = tl.load(bias_ptr + oc)
    acc += bias
    # ReLU
    acc = tl.maximum(acc, 0.0)
    # store
    tl.store(
        out_ptr + (n * out_ch + oc) * out_h * out_w + oy[:, None] * out_w + ox[None, :],
        acc,
        mask=((oy >= 0) & (oy < out_h))[:, None] & ((ox >= 0) & (ox < out_w))[None, :],
    )


@triton.jit
def _min_clamp_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.5)
    tl.store(out_ptr + offs, tl.minimum(x, 0.5), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.layer_config = layer_config
        self.n_layers = 1 + layer_config[0]
        # store weights/biases as buffers
        self._params = []
        for i in range(self.n_layers):
            ic = in_channels if i == 0 else out_channels
            oc = out_channels
            w = torch.randn(oc, ic, kernel_size, kernel_size) * (1.0 / (ic * kernel_size * kernel_size) ** 0.5)
            b = torch.zeros(oc)
            self._params.append((w, b))

    def _forward_conv(self, x, w, b, stride, pad, out_h, out_w):
        batch, in_ch, in_h, in_w = x.shape
        out_ch = w.shape[0]
        BLOCK_H = 8
        BLOCK_W = 8
        grid = (batch * out_ch * (out_h // BLOCK_H) * (out_w // BLOCK_W),)
        out = torch.empty((batch, out_ch, out_h, out_w), device=x.device, dtype=torch.float32)
        _conv2d_relu_kernel[grid](
            x, w, b, out,
            batch, in_ch, out_ch, in_h, in_w, out_h, out_w,
            stride, pad,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
            KSIZE=self.kernel_size,
        )
        return out

    def forward(self, x):
        x = x.contiguous()
        for i in range(self.n_layers):
            w, b = self._params[i]
            stride = self.stride if i == 0 else 1
            pad = self.padding
            in_h, in_w = x.shape[2], x.shape[3]
            out_h = (in_h + 2 * pad - self.kernel_size) // stride + 1
            out_w = (in_w + 2 * pad - self.kernel_size) // stride + 1
            x = self._forward_conv(x, w, b, stride, pad, out_h, out_w)
        # min clamp
        numel = x.numel()
        BLOCK = 1024
        grid = ((numel + BLOCK - 1) // BLOCK,)
        out = torch.empty_like(x)
        _min_clamp_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out
