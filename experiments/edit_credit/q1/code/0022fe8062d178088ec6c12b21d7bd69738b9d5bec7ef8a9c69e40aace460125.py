import torch
import triton
import triton.language as tl


@triton.jit
def _add_div_loop_kernel(X, Y, add_value, div_value, n_elements, BLOCK_SIZE: tl.constexpr):
    start_pid = tl.program_id(0)
    step_size = tl.num_programs(0)
    for block_start in tl.range(start_pid, tl.cdiv(n_elements, BLOCK_SIZE), step_size):
        offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(X + offsets, mask=mask)
        result = (x + add_value) / div_value
        tl.store(Y + offsets, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, add_value, div_value):
        super().__init__()
        self.add_value = add_value
        self.div_value = div_value

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        n_blocks = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        if n_blocks > 65535:
            n_blocks = 65535
        grid = (n_blocks,)
        _add_div_loop_kernel[grid](x, y, self.add_value, self.div_value, n_elements,
                                   BLOCK_SIZE=BLOCK_SIZE)
        return y
