import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_div_kernel(x_ptr, divisor_ptr, out_ptr, total_elements,
                         BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # divisor is shape (1, 64, 1, 1); element index along dim1 = (flat // (32*32)) % 64
    # We process tiles; for each tile compute the divisor per element.
    # total_elements = 128*64*32*32
    # stride of dim1 in flat index: 32*32 = 1024
    # dim1 index = (idx // 1024) % 64
    tile_start = pid * BLOCK
    # loop with num_programs stride
    offset = tile_start
    while offset < total_elements:
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < total_elements
        x = tl.load(x_ptr + idx, mask=mask)
        # sigmoid
        s = tl.sigmoid(x)
        # divisor index: dim1 = (idx // 1024) % 64
        dim1_idx = (idx // 1024) % 64
        d = tl.load(divisor_ptr + dim1_idx, mask=mask, other=1.0)
        result = s / d
        tl.store(out_ptr + idx, result, mask=mask)
        offset += num_progs * BLOCK


class ModelNew(nn.Module):
    def __init__(self, input_shape, divisor_shape):
        super().__init__()
        self.divisor = nn.Parameter(torch.randn(divisor_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        total_elements = x.numel()
        BLOCK = 4096
        grid = (256,)
        _sigmoid_div_kernel[grid](
            x, self.divisor, out, total_elements,
            BLOCK=BLOCK,
        )
        return out
