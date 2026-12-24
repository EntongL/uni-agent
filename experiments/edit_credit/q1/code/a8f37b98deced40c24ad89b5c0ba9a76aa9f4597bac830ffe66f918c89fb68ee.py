import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_add_kernel(x_ptr, out_ptr, num_elements,
                            negative_slope, added_value,
                            BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    start = pid * BLOCK
    total_blocks = (num_elements + BLOCK - 1) // BLOCK
    for b in range(start // BLOCK, total_blocks, num_progs):
        idx = b * BLOCK + tl.arange(0, BLOCK)
        mask = idx < num_elements
        x = tl.load(x_ptr + idx, mask=mask)
        y = tl.where(x > 0, x, x * negative_slope)
        y = y + added_value
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, negative_slope, added_value):
        super().__init__()
        self.negative_slope = negative_slope
        self.added_value = added_value

    def forward(self, x):
        out = torch.empty_like(x)
        num_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _leaky_relu_add_kernel[grid](
            x, out, num_elements,
            self.negative_slope, self.added_value,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
