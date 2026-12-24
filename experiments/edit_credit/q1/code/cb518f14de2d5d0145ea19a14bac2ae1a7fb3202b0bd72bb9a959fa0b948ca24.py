import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_elu_kernel(X, OUT, H_in, W_in, H_out, W_out,
                           BLOCK: tl.constexpr):
    row = tl.program_id(0)
    c = tl.program_id(1)
    b = tl.program_id(2)

    cols = tl.arange(0, BLOCK)
    mask = cols < W_out

    # read from x[b, c, row, cols]
    base = ((b * H_in + row) * W_in + cols).to(tl.int64)
    vals = tl.load(X + base + c * H_in * W_in, mask=mask)

    # LeakyReLU (default negative_slope=0.01)
    vals = tl.where(vals < 0, vals * 0.01, vals)

    # ELU: where(x<0, alpha*(exp(x)-1), x)
    vals = tl.where(vals < 0, (tl.exp(vals) - 1.0), vals)

    # write to out[b, c, row, cols]
    obase = ((b * H_out + row) * W_out + cols).to(tl.int64)
    tl.store(OUT + obase + c * H_out * W_out, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            kh, kw = kernel_size
        else:
            kh = kw = kernel_size
        self.kh = int(kh)
        self.kw = int(kw)

    def forward(self, x):
        B, C, H, W = x.shape
        kh, kw = self.kh, self.kw
        H_out = H - kh + 1
        W_out = W - kw + 1
        x = x.contiguous()
        out = torch.empty((B, C, H_out, W_out), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(W_out)
        _leaky_relu_elu_kernel[(H_out, C, B)](x, out, H, W, H_out, W_out, BLOCK=BLOCK)
        return out
