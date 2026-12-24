import torch
import torch.nn as nn
import triton
import triton.language as tl


# Canonical Triton structure: a FIXED grid of 256 programs, each looping over
# its assigned tiles with tl.program_id(0) % tl.num_programs(0).  For each
# (batch, channel) slice the program reduces the 2D MaxPool2d window
# (stride == kernel_size) and then applies LeakyReLU and ELU.
@triton.jit
def _maxpool_leakyrelu_elu_kernel(
    X, Y,
    B, C,
    H_in, W_in,
    H_out, W_out,
    K_h, K_w,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    NUM = tl.num_programs(0)

    neg_inf = -float("inf")

    for t in tl.range(pid, B * C, NUM):
        b = t // C
        c = t % C
        x_in = X + (b * C + c) * H_in * W_in
        y_in = Y + (b * C + c) * H_out * W_out

        # iterate over the (H_out, W_out) pooling-output tiles in row-major order
        for h in tl.range(0, H_out):
            for w in tl.range(0, W_out):
                acc = tl.full((), neg_inf, dtype=X.dtype.element_ty)
                for kh in tl.range(0, K_h):
                    for kw in tl.range(0, K_w):
                        src = tl.load(x_in + (h * K_h + kh) * W_in + (w * K_w + kw))
                        acc = tl.maximum(acc, src)
                # LeakyReLU default negative_slope=0.01
                lr = tl.where(acc < 0.0, acc * 0.01, acc)
                # ELU default alpha=1.0: x>0 -> x ; x<=0 -> exp(x)-1
                val = tl.where(lr > 0.0, lr, tl.exp(lr) - 1.0)
                tl.store(y_in + h * W_out + w, val)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            self.kh, self.kw = int(kernel_size[0]), int(kernel_size[1])
        else:
            self.kh = self.kw = int(kernel_size)
        self.in_channels = int(in_channels)

    def forward(self, x):
        B, C, H_in, W_in = x.shape
        kh, kw = self.kh, self.kw
        H_out = (H_in - kh) // kh + 1
        W_out = (W_in - kw) // kw + 1
        out = torch.empty((B, C, H_out, W_out), device=x.device, dtype=x.dtype)

        BLOCK = 16
        _maxpool_leakyrelu_elu_kernel[(256,)](
            x, out,
            B, C,
            H_in, W_in,
            H_out, W_out,
            kh, kw,
            BLOCK=BLOCK,
        )
        return out
