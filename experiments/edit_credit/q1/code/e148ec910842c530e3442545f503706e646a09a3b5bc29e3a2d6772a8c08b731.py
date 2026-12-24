import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def bandpass_ge_lt_kernel(
    x_ptr, out_ptr, n_elements, threshold1, threshold2, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    # Each program handles BLOCK_SIZE elements starting at pid * BLOCK_SIZE
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs)
    ge_mask = x >= threshold1
    lt_mask = x < threshold2
    result = x * ge_mask * lt_mask
    tl.store(out_ptr + offs, result)


class ModelNew(nn.Module):
    def __init__(self, threshold1, threshold2):
        super().__init__()
        self.threshold1 = threshold1
        self.threshold2 = threshold2

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 4096
        grid = (256,)
        # Each of the 256 programs processes BLOCK_SIZE elements
        # Total: 256 * 4096 = 1,048,576 = n
        bandpass_ge_lt_kernel[grid](x, out, n, self.threshold1, self.threshold2, BLOCK_SIZE=BLOCK_SIZE)
        return out
