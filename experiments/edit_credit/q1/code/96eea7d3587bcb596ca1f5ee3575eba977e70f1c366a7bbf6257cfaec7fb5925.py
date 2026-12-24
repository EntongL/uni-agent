import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_pool_conv_kernel(
    x_ptr, w_ptr, out_ptr,
    N, C, H, W,
    OH, OW,
    C_out, H_out, W_out,
    KH, KW,
    SH, SW,
    PH, PW,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // (C_out * H_out * W_out)
    rem = pid % (C_out * H_out * W_out)
    co = rem // (H_out * W_out)
    rem2 = rem % (H_out * W_out)
    oh = rem2 // W_out
    ow = rem2 % W_out

    h_in = oh * SH - PH
    w_in = ow * SW - PW

    # Pre-compute pooled values for all (ci, ph, pw) in the receptive field
    # Receptive field is KH x KW = 2x2, so we need at most 4 pooled values per ci
    # For each ci, compute the pooled values and accumulate

    acc = tl.zeros((), dtype=tl.float32)
    for ci in range(C):
        for kh in range(KH):
            for kw in range(KW):
                ph = h_in + kh
                pw = w_in + kw
                if (ph >= 0) & (ph < OH) & (pw >= 0) & (pw < OW):
                    h_start = (ph * H) // OH
                    h_end = ((ph + 1) * H) // OH
                    w_start = (pw * W) // OW
                    w_end = ((pw + 1) * W) // OW

                    h_range = h_end - h_start
                    w_range = w_end - w_start

                    h_offsets = tl.arange(0, BLOCK_H)
                    w_offsets = tl.arange(0, BLOCK_W)
                    h_mask = h_offsets < h_range
                    w_mask = w_offsets < w_range
                    mask = h_mask[:, None] & w_mask[None, :]

                    base = x_ptr + (n * C + ci) * H * W + h_start * W + w_start
                    block = tl.load(base + h_offsets[:, None] * W + w_offsets[None, :],
                                    mask=mask, other=0.0)
                    total = tl.sum(block)
                    count = tl.sum(mask.to(tl.float32))
                    pooled_val = total / count

                    w_val = tl.load(w_ptr + (co * C + ci) * KH * KW + kh * KW + kw)
                    acc += pooled_val * w_val

    tl.store(out_ptr + (n * C_out + co) * H_out * W_out + oh * W_out + ow, acc)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if isinstance(kernel_size, (tuple, list)):
            self.kh, self.kw = kernel_size
        else:
            self.kh = self.kw = kernel_size
        if isinstance(stride, (tuple, list)):
            self.sh, self.sw = stride
        else:
            self.sh = self.sw = stride
        if isinstance(padding, (tuple, list)):
            self.ph, self.pw = padding
        else:
            self.ph = self.pw = padding
        self.bias = bias
        self.pool_kernel = kernel_size
        # Use a nested module to match the reference's parameter path: conv.weight
        self.conv = nn.Module()
        self.conv.weight = nn.Parameter(torch.empty(out_channels, in_channels, self.kh, self.kw))
        nn.init.kaiming_uniform_(self.conv.weight, a=0)

    def forward(self, x):
        N, C, H, W = x.shape
        if isinstance(self.pool_kernel, (tuple, list)):
            OH, OW = self.pool_kernel
        else:
            OH = OW = self.pool_kernel

        H_out = (OH + 2 * self.ph - self.kh) // self.sh + 1
        W_out = (OW + 2 * self.pw - self.kw) // self.sw + 1

        block_h = (H + OH - 1) // OH
        block_w = (W + OW - 1) // OW
        bh = 1
        while bh < block_h:
            bh *= 2
        bw = 1
        while bw < block_w:
            bw *= 2

        out = torch.empty(N, self.out_channels, H_out, W_out, device=x.device, dtype=x.dtype)
        grid = (N * self.out_channels * H_out * W_out,)
        _fused_pool_conv_kernel[grid](
            x, self.conv.weight, out,
            N, C, H, W,
            OH, OW,
            self.out_channels, H_out, W_out,
            self.kh, self.kw,
            self.sh, self.sw,
            self.ph, self.pw,
            BLOCK_H=bh, BLOCK_W=bw,
        )
        return out
