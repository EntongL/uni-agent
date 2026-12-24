import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(
    x_ptr, w_ptr, out_ptr,
    x_h, x_w, out_h, out_w, nc,
    pad_h, pad_w, value,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    total = out_h * out_w
    # each program handles one (n,c) slice, looping over the out_h*out_w elems
    n_c = pid
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        oh = idx // out_w
        ow = idx % out_w
        sx = oh - pad_h
        sy = ow - pad_w
        in_mask = mask & (sx >= 0) & (sx < x_h) & (sy >= 0) & (sy < x_w)
        x_idx = n_c * x_h * x_w + sx * x_w + sy
        xv = tl.load(x_ptr + x_idx, mask=in_mask, other=value)
        wv = tl.load(w_ptr + n_c * total + idx, mask=mask, other=0.0)
        result = xv + wv * xv
        tl.store(out_ptr + n_c * total + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height, value, input_shape, weight_shape):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.value = value
        self.weight = nn.Parameter(torch.randn(weight_shape))
        self._input_shape = input_shape
        self._weight_shape = weight_shape

    def forward(self, x):
        n, c, h, w = x.shape
        out_h = h + 2 * self.pad_height
        out_w = w + 2 * self.pad_width
        out = torch.empty((n, c, out_h, out_w), device=x.device, dtype=x.dtype)
        nc = n * c
        grid = (nc,)
        BLOCK = 1024
        _pad_addcmul_kernel[grid](
            x, self.weight, out,
            h, w, out_h, out_w, nc,
            self.pad_height, self.pad_width, self.value,
            BLOCK=BLOCK,
        )
        return out
