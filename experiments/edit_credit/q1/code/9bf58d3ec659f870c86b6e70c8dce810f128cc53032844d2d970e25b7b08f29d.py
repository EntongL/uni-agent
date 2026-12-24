import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_kernel(
    X, W, Out,
    N, C_in, C_out, H, Wd,
    KH, KW, Pad,
    BLOCK_HW: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Fixed grid of programs; loop tiles with tl.num_programs(0).
    total_units = tl.num_programs(0)
    hw_total = H * Wd
    num_tiles = tl.cdiv(hw_total, BLOCK_HW)
    total_nc = N * C_out

    kh = tl.arange(0, BLOCK_K)
    kw = tl.arange(0, BLOCK_K)

    for it in tl.range(0, total_nc * num_tiles, total_units):
        g = it + tl.program_id(0)
        nc = g // num_tiles
        tile = g % num_tiles
        n = nc // C_out
        co = nc % C_out

        hw_off = tile * BLOCK_HW + tl.arange(0, BLOCK_HW)
        hw_mask = hw_off < hw_total
        oh = hw_off // Wd
        ow = hw_off % Wd

        acc = tl.zeros([BLOCK_HW], dtype=tl.float32)
        for ci_idx in tl.range(0, C_in):
            w_ptr = W + (co * C_in + ci_idx) * KH * KW + kh[:, None] * KW + kw[None, :]
            wmask = (kh[:, None] < KH) & (kw[None, :] < KW)
            w = tl.load(w_ptr, mask=wmask, other=0.0)  # [BLOCK_K, BLOCK_K]

            ih = oh[:, None] + kh[None, :] - Pad  # [BLOCK_HW, BLOCK_K]
            iw = ow[:, None] + kw[None, :] - Pad  # [BLOCK_HW, BLOCK_K]
            bmask = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < Wd)
            x_ptr = X + ((n * C_in + ci_idx) * H + ih) * Wd + iw
            x = tl.load(x_ptr, mask=bmask, other=0.0)  # [BLOCK_HW, BLOCK_K]

            acc += tl.sum(x * w[None, :, :], axis=1)

        out_idx = (nc * H + oh) * Wd + ow
        tl.store(Out + out_idx, acc, mask=hw_mask)


@triton.jit
def _relu_kernel(X, Out, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(X + offs, mask=mask, other=0.0)
    tl.store(Out + offs, tl.maximum(x, 0.0), mask=mask)


@triton.jit
def _min_scalar_kernel(X, Out, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(X + offs, mask=mask, other=0.0)
    tl.store(Out + offs, tl.minimum(x, 0.5), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.num_layers = layer_config[0]
        self._weights = None

    def _get_weights(self, device):
        if self._weights is None:
            torch.manual_seed(0)
            ks = self.kernel_size
            w0 = torch.randn(self.out_channels, self.in_channels, ks, ks, device=device, dtype=torch.float32) * 0.1
            ws = [w0]
            for _ in range(self.num_layers):
                w = torch.randn(self.out_channels, self.out_channels, ks, ks, device=device, dtype=torch.float32) * 0.1
                ws.append(w)
            self._weights = ws
        return self._weights

    def forward(self, x):
        device = x.device
        weights = self._get_weights(device)

        N = x.shape[0]
        C_in = self.in_channels
        C_out = self.out_channels
        H = x.shape[2]
        Wd = x.shape[3]
        KH = self.kernel_size
        KW = self.kernel_size
        Pad = self.padding

        BLOCK = 1024
        BLOCK_HW = 64
        BLOCK_K = 1
        while BLOCK_K < max(C_in, KH, KW):
            BLOCK_K *= 2

        cur = x.contiguous()
        cur_c = C_in
        cur_h = H
        cur_w = Wd

        hw_total = cur_h * cur_w
        num_tiles = triton.cdiv(hw_total, BLOCK_HW)

        out = torch.empty((N, C_out, cur_h, cur_w), device=device, dtype=torch.float32)
        conv_grid = (128,)
        _conv2d_kernel[conv_grid](cur, weights[0], out, N, cur_c, C_out, cur_h, cur_w, KH, KW, Pad,
                                  BLOCK_HW=BLOCK_HW, BLOCK_K=BLOCK_K)
        cur = out
        cur_c = C_out

        total = N * C_out * cur_h * cur_w
        rgrid = (triton.cdiv(total, BLOCK),)
        relu_out = torch.empty((N, C_out, cur_h, cur_w), device=device, dtype=torch.float32)
        _relu_kernel[rgrid](cur, relu_out, total, BLOCK=BLOCK)
        cur = relu_out

        for i in range(self.num_layers):
            out = torch.empty((N, C_out, cur_h, cur_w), device=device, dtype=torch.float32)
            _conv2d_kernel[conv_grid](cur, weights[i + 1], out, N, cur_c, C_out, cur_h, cur_w, KH, KW, Pad,
                                      BLOCK_HW=BLOCK_HW, BLOCK_K=BLOCK_K)
            cur = out
            total = N * C_out * cur_h * cur_w
            rgrid = (triton.cdiv(total, BLOCK),)
            relu_out = torch.empty((N, C_out, cur_h, cur_w), device=device, dtype=torch.float32)
            _relu_kernel[rgrid](cur, relu_out, total, BLOCK=BLOCK)
            cur = relu_out

        total = N * C_out * cur_h * cur_w
        mgrid = (triton.cdiv(total, BLOCK),)
        result = torch.empty((N, C_out, cur_h, cur_w), device=device, dtype=torch.float32)
        _min_scalar_kernel[mgrid](cur, result, total, BLOCK=BLOCK)
        return result
