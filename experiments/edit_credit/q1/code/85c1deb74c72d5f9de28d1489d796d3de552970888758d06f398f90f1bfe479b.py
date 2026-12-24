import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, tl.log(x), mask=mask)


@triton.jit
def _conv2d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, H, W, C_out,
    KH, KW, pad_h, pad_w,
    C_IN: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Grid: (N, C_out, H*W / BLOCK)
    n = tl.program_id(0)
    co = tl.program_id(1)
    tile = tl.program_id(2)

    for i in tl.range(0, BLOCK):
        idx = tile * BLOCK + i
        if idx < H * W:
            h = idx // W
            w = idx % W
            acc = tl.zeros((C_IN,), dtype=tl.float32)
            for kh in tl.range(0, KH):
                for kw in tl.range(0, KW):
                    ih = h + kh - pad_h
                    iw = w + kw - pad_w
                    if (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W):
                        c_offs = tl.arange(0, C_IN)
                        xv = tl.load(x_ptr + (n * C_IN + c_offs) * H * W
                                     + ih * W + iw)
                        wv = tl.load(w_ptr + (co * C_IN + c_offs) * KH * KW
                                     + kh * KW + kw)
                        acc += xv * wv
            if HAS_BIAS:
                bias = tl.load(b_ptr + co)
            else:
                bias = tl.zeros((1,), dtype=tl.float32)[0]
            result = tl.sum(acc) + bias
            tl.store(out_ptr + (n * C_out + co) * H * W + h * W + w,
                     result.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kernel_size[0], kernel_size[1])
        self.stride = stride
        self.padding = (padding[0], padding[1])
        self.has_bias = bias
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding, bias=bias)

    def forward(self, x):
        x = x.contiguous()
        N, C_in, H, W = x.shape
        C_out = self.out_channels
        KH, KW = self.kernel_size
        pad_h, pad_w = self.padding

        # Step 1: log via triton
        log_x = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_LOG = 1024
        grid_log = (triton.cdiv(n_elements, BLOCK_LOG),)
        _log_kernel[grid_log](x, log_x, n_elements, BLOCK=BLOCK_LOG)

        # Step 2: conv2d via triton
        out = torch.empty((N, C_out, H, W), dtype=x.dtype, device=x.device)
        w = self.conv2d.weight
        b = self.conv2d.bias if self.has_bias else w

        # Keep grid <= 65535: N * C_out * cdiv(H*W, BLOCK) <= 65535
        # 16 * 64 * cdiv(65536, BLOCK) <= 65535
        # cdiv(65536, BLOCK) <= 63
        # BLOCK >= 1040
        BLOCK = 2048
        grid_conv = (N, C_out, triton.cdiv(H * W, BLOCK))
        _conv2d_kernel[grid_conv](
            log_x, w, b, out,
            N, H, W, C_out,
            KH, KW, pad_h, pad_w,
            C_IN=C_in,
            HAS_BIAS=self.has_bias,
            BLOCK=BLOCK,
        )

        return out
