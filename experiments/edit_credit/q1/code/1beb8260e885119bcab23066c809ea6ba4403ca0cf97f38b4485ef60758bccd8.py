import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_tanh_relu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C, H, W, OH, OW, K, OF,
    BLOCK_N: tl.constexpr,
    BLOCK_OF: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    pid = tl.program_id(0)
    # Each program handles BLOCK_N x BLOCK_OF x BLOCK_HW outputs
    # Grid: (N / BLOCK_N) * (OF / BLOCK_OF) * (OH*OW / BLOCK_HW)
    hw_total = OH * OW
    hw_blocks = tl.cdiv(hw_total, BLOCK_HW)
    of_blocks = OF // BLOCK_OF

    n_idx = pid // (of_blocks * hw_blocks)
    rem = pid % (of_blocks * hw_blocks)
    of_idx = rem // hw_blocks
    hw_idx = rem % hw_blocks

    n_off = n_idx * BLOCK_N + tl.arange(0, BLOCK_N)
    of_off = of_idx * BLOCK_OF + tl.arange(0, BLOCK_OF)
    hw_lin = hw_idx * BLOCK_HW + tl.arange(0, BLOCK_HW)
    hw_mask = hw_lin < hw_total
    oh = hw_lin // OW
    ow = hw_lin % OW

    # Load weight block: (BLOCK_OF, C*K*K)
    # We'll loop over c and kh,kw
    acc = tl.zeros((BLOCK_N, BLOCK_OF, BLOCK_HW), dtype=tl.float32)

    for c in range(0, C):
        for kh in range(0, K):
            for kw in range(0, K):
                ih = oh + kh
                iw = ow + kw
                # Load x: (BLOCK_N, BLOCK_HW)
                x_mask = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W) & hw_mask
                xv = tl.load(x_ptr + n_off[:, None] * (C * H * W)
                             + c * (H * W)
                             + ih[None, :] * W + iw[None, :],
                             mask=x_mask, other=0.0)
                # Load w: (BLOCK_OF,)
                wv = tl.load(w_ptr + of_off * (C * K * K)
                             + c * (K * K) + kh * K + kw)
                acc += xv[:, None, :] * wv[None, :, None]

    bias = tl.load(b_ptr + of_off)
    result = acc + bias[None, :, None]
    result = tl.math.tanh(result)
    result = tl.maximum(result, 0.0)
    tl.store(out_ptr + n_off[:, None, None] * (OF * OH * OW)
             + of_off[None, :, None] * (OH * OW)
             + hw_lin[None, None, :],
             result, mask=hw_mask[None, None, :])


class ModelNew(nn.Module):
    def __init__(self, input_channels, kernel_size, num_filters):
        super().__init__()
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.num_filters = num_filters
        self.conv = nn.Conv2d(input_channels, num_filters, kernel_size)

    def forward(self, x):
        weight = self.conv.weight
        bias = self.conv.bias
        N, C, H, W = x.shape
        K = self.kernel_size
        OF = self.num_filters
        OH = H - K + 1
        OW = W - K + 1

        out = torch.empty((N, OF, OH, OW), device=x.device, dtype=torch.float32)

        BLOCK_N = 4
        BLOCK_OF = 32
        BLOCK_HW = 32
        hw_total = OH * OW
        grid = (N // BLOCK_N * (OF // BLOCK_OF) * ((hw_total + BLOCK_HW - 1) // BLOCK_HW),)
        _conv2d_tanh_relu_kernel[grid](
            x, weight, bias, out,
            N, C, H, W, OH, OW, K, OF,
            BLOCK_N=BLOCK_N,
            BLOCK_OF=BLOCK_OF,
            BLOCK_HW=BLOCK_HW,
        )
        return out.to(x.dtype)
