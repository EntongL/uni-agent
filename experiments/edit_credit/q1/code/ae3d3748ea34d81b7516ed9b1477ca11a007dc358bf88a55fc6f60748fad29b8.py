import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_select_kernel(cond_ptr, in1_ptr, in2_ptr, out_ptr, total_elements,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements
    c = tl.load(cond_ptr + offs, mask=mask)
    a = tl.load(in1_ptr + offs, mask=mask)
    b = tl.load(in2_ptr + offs, mask=mask)
    sel = (c > 0)
    res = tl.where(sel, a, b)
    tl.store(out_ptr + offs, res, mask=mask)


@triton.jit
def _all_equal_kernel(in1_ptr, in2_ptr, out_ptr, total_elements,
                      BLOCK_SIZE: tl.constexpr):
    # Single program loops over all elements, accumulates any-not-equal flag.
    not_equal_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for start in tl.range(0, total_elements, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < total_elements
        a = tl.load(in1_ptr + offs, mask=mask, other=0.0)
        b = tl.load(in2_ptr + offs, mask=mask, other=0.0)
        ne = (a != b).to(tl.int32)
        ne = tl.where(mask, ne, 0)
        not_equal_acc += ne
    any_ne = tl.sum(not_equal_acc, axis=0)
    eq_val = (any_ne == 0).to(tl.int8)
    tl.store(out_ptr, eq_val)


class ModelNew(nn.Module):
    def __init__(self, condition_shape, input_shape):
        super().__init__()
        self.condition = nn.Parameter(torch.randn(condition_shape))
        self.input1 = nn.Parameter(torch.randn(input_shape))
        self.input2 = nn.Parameter(torch.randn(input_shape))

    def forward(self, condition, input1, input2):
        cond_c = condition.contiguous()
        in1_c = input1.contiguous()
        in2_c = input2.contiguous()

        shape = input1.shape
        total_elements = in1_c.numel()

        x = torch.empty_like(in1_c)
        y = torch.empty((), device=in1_c.device, dtype=torch.bool)
        y_i8 = y.view(torch.int8)

        BLOCK_SIZE = 1024
        grid_where = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _where_select_kernel[grid_where](
            cond_c, in1_c, in2_c, x, total_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        REDUCTION_BLOCK = 1024
        _all_equal_kernel[(1,)](
            in1_c, in2_c, y_i8, total_elements,
            BLOCK_SIZE=REDUCTION_BLOCK,
        )

        return x, y
