import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_split_cat_kernel(x_ptr, y_ptr, total,
                            min_val, max_val,
                            BLOCK_SIZE: tl.constexpr):
    # x and y share the same flattened layout: split along dim then cat along
    # the same dim restores the original element order, so the fused result is
    # a full-tensor clamp. Iterate a fixed grid of programs looping tiles.
    base = tl.program_id(0)
    step = tl.num_programs(0) * BLOCK_SIZE
    for start in tl.range(base * BLOCK_SIZE, total, step):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        x = tl.load(x_ptr + offs, mask=mask)
        x = tl.clamp(x, min_val, max_val)
        tl.store(y_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, split_size, num_splits, min_value, max_value):
        super().__init__()
        self.input_size = input_size
        self.split_size = split_size
        self.num_splits = num_splits
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        orig_shape = x.shape
        orig_strides = x.stride()
        orig_elem_size = x.element_size()
        dtype = x.dtype
        device = x.device
        x_flat = x.contiguous().view(-1)
        total = x_flat.numel()
        y = torch.empty_like(x_flat)
        min_val = float(self.min_value)
        max_val = float(self.max_value)

        if total > 0:
            BLOCK_SIZE = 1024
            NUM_PROGS = 256
            _clamp_split_cat_kernel[(NUM_PROGS,)](
                x_flat, y, total, min_val, max_val,
                BLOCK_SIZE=BLOCK_SIZE,
            )

        return y.view(orig_shape)


if __name__ == "__main__":
    # quick local sanity (not used by evaluator)
    m = ModelNew(3, 100, 2, -1.0, 1.0)
    t = torch.randn(4, 3, 400, 400)
    ref = torch.clamp(t, -1.0, 1.0)
    out = m(t)
    print(torch.allclose(out, ref), out.shape)
