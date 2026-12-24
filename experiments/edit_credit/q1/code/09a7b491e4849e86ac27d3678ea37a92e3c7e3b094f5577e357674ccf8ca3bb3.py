import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_softplus_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C, H, W, K, O, OH, OW,
    stride, pad, dil,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    num_p = (OH // BLOCK_H) * (OW // BLOCK_W)
    n = pid // num_p
    rem = pid % num_p
    oh = (rem // (OW // BLOCK_W)) * BLOCK_H
    ow = (rem % (OW // BLOCK_W)) * BLOCK_W

    # 2D index tiles for the [BLOCK_H, BLOCK_W] output pixels handled by this program
    ph = oh + tl.arange(0, BLOCK_H)[:, None]
    pw = ow + tl.arange(0, BLOCK_W)[None, :]
    valid = (ph < OH) & (pw < OW)

    for o in range(O):
        acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
        for ic in range(C):
            for kh in range(K):
                for kw in range(K):
                    ih = ph * stride - pad + kh * dil
                    iw = pw * stride - pad + kw * dil

                    xrow = ih * W + iw
                    m = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

                    xp = x_ptr + n * C * H * W + ic * H * W + xrow
                    xv = tl.load(xp, mask=m, other=0.0).to(tl.float32)

                    wp = w_ptr + o * C * K * K + ic * K * K + kh * K + kw
                    wv = tl.load(wp)
                    acc += xv * wv

        # bias as a scalar broadcasts to the [BLOCK_H, BLOCK_W] tile
        bv = tl.load(b_ptr + o).to(tl.float32)
        acc = acc + bv

        # softplus
        y = tl.log(1.0 + tl.exp(acc))

        # 2D output offsets matching the [BLOCK_H, BLOCK_W] tile
        orow = ph * OW + pw
        op = out_ptr + n * O * OH * OW + o * OH * OW + orow
        tl.store(op, y.to(out_ptr.dtype.element_ty), mask=valid)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.empty(out_channels))

    def forward(self, x):
        x = x.contiguous()
        device = x.device
        N, C, H, W = x.shape
        K = self.kernel_size
        O = self.out_channels
        OH = (H + 2 * self.padding - self.dilation * (K - 1) - 1) // self.stride + 1
        OW = (W + 2 * self.padding - self.dilation * (K - 1) - 1) // self.stride + 1

        out = torch.empty(N, O, OH, OW, device=device, dtype=x.dtype)

        BLOCK_H = 2
        BLOCK_W = 2
        grid = (N * (OH // BLOCK_H) * (OW // BLOCK_W),)
        _conv2d_softplus_kernel[grid](
            x, self.weight, self.bias, out,
            N, C, H, W, K, O, OH, OW,
            self.stride, self.padding, self.dilation,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
            num_warps=4,
        )
        return out
