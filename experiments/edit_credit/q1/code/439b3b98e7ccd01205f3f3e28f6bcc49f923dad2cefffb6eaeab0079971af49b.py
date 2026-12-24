import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_tanh_kernel(
    out_ptr,
    x0_ptr, x1_ptr, x2_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    # out shape: (3, B, F) contiguous, total = 3 * n_elements
    # We index by element index within a single plane (n_elements each).
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, nprog * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        v0 = tl.load(x0_ptr + idx, mask=mask)
        v1 = tl.load(x1_ptr + idx, mask=mask)
        v2 = tl.load(x2_ptr + idx, mask=mask)
        tl.store(out_ptr + idx, tl.math.tanh(v0), mask=mask)
        tl.store(out_ptr + n_elements + idx, tl.math.tanh(v1), mask=mask)
        tl.store(out_ptr + 2 * n_elements + idx, tl.math.tanh(v2), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, *inputs):
        x0, x1, x2 = inputs[0], inputs[1], inputs[2]
        shape = x0.shape
        n_elements = x0.numel()
        out = torch.empty((3,) + tuple(shape), device=x0.device, dtype=x0.dtype)
        BLOCK = 1024
        grid = (256,)
        _stack_tanh_kernel[grid](
            out, x0, x1, x2, n_elements, BLOCK=BLOCK,
        )
        return out
