import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad_kernel(
    x_ptr,
    y_ptr,
    in_features,
    H,
    W,
    pad,
    total_out,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    out_h = H + 2 * pad
    out_w = W + 2 * pad
    out_c = in_features + 2 * pad
    hw_size = out_h * out_w
    stride_c = hw_size
    stride_h = out_w

    for base in range(pid * BLOCK, total_out, nprog * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total_out

        # Decompose linear output index -> (n, c, o, p)
        t = idx
        p = t % out_w
        t1 = t // out_w
        o = t1 % out_h
        t2 = t1 // out_h
        c = t2 % out_c
        n = t2 // out_c

        # Source index in x (N, in_features, H, W)
        s = c - pad
        r = o - pad
        valid = (s >= 0) & (s < in_features) & (r >= 0) & (r < H) & mask

        in_stride_c = H * W
        in_stride_h = W
        src = n * in_stride_c + s * in_stride_c + r * W + p

        val = tl.load(x_ptr + src, mask=valid, other=0.0)
        val = tl.maximum(val, 0.0)
        val = tl.where(valid, val, 0.0)

        tl.store(y_ptr + idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, padding_size):
        super().__init__()
        self.relu = nn.ReLU()
        self.padding_size = padding_size
        self.in_features = in_features

    def forward(self, x):
        N, C, H, W = x.shape
        pad = self.padding_size
        out_c = C + 2 * pad
        out_h = H + 2 * pad
        out_w = W + 2 * pad
        total_out = N * out_c * out_h * out_w

        y = torch.zeros((N, out_c, out_h, out_w), device=x.device, dtype=x.dtype)

        BLOCK = 1024
        grid = (256,)
        _relu_pad_kernel[grid](
            x,
            y,
            C,
            H,
            W,
            pad,
            total_out,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return y.contiguous()
