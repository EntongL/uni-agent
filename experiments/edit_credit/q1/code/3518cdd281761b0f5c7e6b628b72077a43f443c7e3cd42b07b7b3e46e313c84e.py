import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(
    x_ptr, weight_ptr, out_ptr,
    N, C, H, W,
    pad_width, pad_height, value,
    total,
    BLOCK: tl.constexpr,
):
    # out shape: (N, C, H + 2*pad_height, W + 2*pad_width)
    out_h = H + 2 * pad_height
    out_w = W + 2 * pad_width

    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for base in range(pid * BLOCK, total, nprog * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total

        # decode linear index into (n, c, oh, ow)
        ow = idx % out_w
        idx2 = idx // out_w
        oh = idx2 % out_h
        idx3 = idx2 // out_h
        c = idx3 % C
        n = idx3 // C

        # padded coordinate in original x
        ih = oh - pad_height
        iw = ow - pad_width
        inside = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

        # load x at (n, c, ih, iw) with zero outside
        x_lin = ((n * C + c) * H + ih) * W + iw
        x_val = tl.load(x_ptr + x_lin, mask=inside & mask, other=0.0)
        x_val = tl.where(inside, x_val, value)

        w_val = tl.load(weight_ptr + idx, mask=mask, other=0.0)

        # addcmul: x + weight * x
        result = x_val + w_val * x_val

        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height, value, input_shape, weight_shape):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.value = value
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        N, C, H, W = x.shape
        out_h = H + 2 * self.pad_height
        out_w = W + 2 * self.pad_width
        out = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        total = N * C * out_h * out_w
        grid = (256,)
        _pad_addcmul_kernel[grid](
            x, self.weight, out,
            N, C, H, W,
            self.pad_width, self.pad_height, self.value,
            total,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
