import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_avgpool2d_kernel(x_ptr, out_ptr,
                           n, c, h_in, w_in, h_out, w_out,
                           ksize, stride,
                           BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_nc = tl.program_id(2)

    n_val = pid_nc // c
    c_val = pid_nc % c

    # output spatial position
    oh = pid_h
    ow = pid_w

    # input top-left corner
    ih0 = oh * stride
    iw0 = ow * stride

    # base pointer for this (n, c)
    base = x_ptr + (n_val * c + c_val) * (h_in * w_in)

    # accumulate over ksize x ksize window
    kh = tl.arange(0, ksize)
    kw = tl.arange(0, ksize)
    ih = ih0 + kh  # [ksize]
    iw = iw0 + kw  # [ksize]

    # element indices: for each (kh, kw) load scalar via 2D offsets
    # We load a ksize x ksize tile
    idx_h = ih[:, None]  # [ksize, 1]
    idx_w = iw[None, :]  # [1, ksize]
    offsets = idx_h * w_in + idx_w  # [ksize, ksize]

    mask = (idx_h < h_in) & (idx_w < w_in)

    vals = tl.load(base + offsets, mask=mask, other=0.0)
    vals = tl.maximum(vals, 0.0)  # ReLU
    cnt = tl.sum(tl.where(mask, 1.0, 0.0))
    s = tl.sum(vals) / cnt

    # store output
    out_off = (n_val * c + c_val) * (h_out * w_out) + oh * w_out + ow
    tl.store(out_ptr + out_off, s)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.kernel_size = 2
        self.stride = 2

    def forward(self, x):
        x = x.contiguous()
        n, c, h_in, w_in = x.shape
        ksize = self.kernel_size
        stride = self.stride
        h_out = (h_in - ksize) // stride + 1
        w_out = (w_in - ksize) // stride + 1

        out = torch.empty((n, c, h_out, w_out), device=x.device, dtype=x.dtype)

        grid = (h_out, w_out, n * c)
        _relu_avgpool2d_kernel[grid](
            x, out,
            n, c, h_in, w_in, h_out, w_out,
            ksize, stride,
            BLOCK_H=1, BLOCK_W=1,
        )
        return out
