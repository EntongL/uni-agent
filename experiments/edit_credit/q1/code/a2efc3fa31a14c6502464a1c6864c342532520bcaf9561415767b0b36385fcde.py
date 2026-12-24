import torch
import triton
import triton.language as tl


@triton.jit
def _add_nan_to_num_kernel(x_ptr, y_ptr, out_ptr, scale, total_elements,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    s = x + y
    # nan_to_num: NaN -> 0, +inf -> +finfo.max, -inf -> -finfo.max
    s = tl.where(tl.isnan(s), 0.0, s)
    finfo_max = tl.finfo(s.dtype).max
    s = tl.where(s == float("inf"), finfo_max, s)
    s = tl.where(s == float("-inf"), -finfo_max, s)
    res = s * scale
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scale_factor):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x, y):
        x_flat = x.contiguous()
        y_flat = y.contiguous()
        out = torch.empty_like(x_flat)
        total_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _add_nan_to_num_kernel[grid](
            x_flat, y_flat, out, self.scale_factor, total_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.view_as(x)


def get_inputs():
    x = torch.randn(16, 128, 64, 64)
    y = torch.randn(16, 128, 64, 64)
    return [x, y]


def get_init_inputs():
    return [0.5]
