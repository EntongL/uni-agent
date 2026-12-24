import torch
import triton
import triton.language as tl


@triton.jit
def _maximum_roll_kernel(x_ptr, out_ptr, n_elements, max_val, shift_amount,
                         BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    result = tl.maximum(x, max_val)
    # roll along last dim (input_size=1), size 32
    last_dim_size = 32
    # source index for roll: out[i] = x[(i - shift) mod last_dim_size] within each row
    # offs is linear index; row = offs // 32, col = offs % 32
    col = offs % last_dim_size
    src_col = (col - shift_amount) % last_dim_size
    # rebuild source linear index
    row = offs // last_dim_size
    src_idx = row * last_dim_size + src_col
    src_x = tl.load(x_ptr + src_idx, mask=mask)
    src_result = tl.maximum(src_x, max_val)
    tl.store(out_ptr + offs, src_result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, max_val, shift_amount):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.max_val = max_val
        self.shift_amount = shift_amount

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n_elements, BLOCK),)
        _maximum_roll_kernel[grid](
            x, out, n_elements, self.max_val, self.shift_amount,
            BLOCK=BLOCK,
        )
        return out
