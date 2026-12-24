import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(
    x_ptr, weight_ptr, out_ptr,
    pad_width, pad_height, value,
    N, C, H, W, OH, OW,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # Each program handles a contiguous chunk of output elements.
    # Total output elements = N * C * OH * OW
    total = N * C * OH * OW
    # Fixed grid of 256 programs; loop tiles with tl.num_programs(0)
    num_progs = tl.num_programs(0)
    # Flat index mapping: out[n, c, oh, ow]
    # For each flat index i:
    #   n = i // (C * OH * OW)
    #   rem = i % (C * OH * OW)
    #   c = rem // (OH * OW)
    #   rem2 = rem % (OH * OW)
    #   oh = rem2 // OW
    #   ow = rem2 % OW
    # Padded input: x[n, c, h, w] where h = oh - pad_height, w = ow - pad_width
    # If h < 0 or h >= H or w < 0 or w >= W: padded value = value
    # result = padded_x + weight[n, c, oh, ow] * padded_x

    # We process BLOCK elements per iteration
    chunk = total // num_progs
    start = pid * chunk
    # Handle remainder
    end = start + chunk
    if pid == num_progs - 1:
        end = total

    for i in range(start, end, BLOCK):
        idx = i + tl.arange(0, BLOCK)
        mask = idx < end
        # Decompose flat index
        n = idx // (C * OH * OW)
        rem = idx % (C * OH * OW)
        c = rem // (OH * OW)
        rem2 = rem % (OH * OW)
        oh = rem2 // OW
        ow = rem2 % OW
        # Original coordinates
        h = oh - pad_height
        w = ow - pad_width
        # Bounds check for original input
        valid = (h >= 0) & (h < H) & (w >= 0) & (w < W) & mask
        # Load padded x
        x_val = tl.where(valid, tl.load(x_ptr + ((n * C + c) * H + h) * W + w, mask=valid, other=0.0), value.to(x_ptr.dtype.element_ty))
        # Load weight
        w_val = tl.load(weight_ptr + ((n * C + c) * OH + oh) * OW + ow, mask=mask, other=0.0)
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
        OH = H + 2 * self.pad_height
        OW = W + 2 * self.pad_width
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (256,)
        _pad_addcmul_kernel[grid](
            x, self.weight, out,
            self.pad_width, self.pad_height, self.value,
            N, C, H, W, OH, OW,
            BLOCK=BLOCK,
        )
        return out
