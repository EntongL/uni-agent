import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_tanh_kernel(
    x0_ptr, x1_ptr, x2_ptr, out_ptr,
    n_elem,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for off in range(pid * BLOCK, n_elem, nprog * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n_elem
        # linear idx -> (stack_idx, row, col)
        col = idx % 256
        row = (idx // 256) % 128
        s = idx // (256 * 128)
        base = s * 128 * 256 + row * 256 + col
        v0 = tl.load(x0_ptr + base, mask=mask, other=0.0)
        v1 = tl.load(x1_ptr + base, mask=mask, other=0.0)
        v2 = tl.load(x2_ptr + base, mask=mask, other=0.0)
        out0 = tl.math.tanh(v0)
        out1 = tl.math.tanh(v1)
        out2 = tl.math.tanh(v2)
        tl.store(out_ptr + idx, out0, mask=mask)
        tl.store(out_ptr + idx + 128 * 256, out1, mask=mask)
        tl.store(out_ptr + idx + 2 * 128 * 256, out2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()

    def forward(self, *inputs):
        x0, x1, x2 = inputs
        n = x0.shape[0] * x0.shape[1]
        out = torch.empty((3, x0.shape[0], x0.shape[1]), device=x0.device, dtype=x0.dtype)
        grid = (256,)
        _stack_tanh_kernel[grid](
            x0, x1, x2, out, n,
            BLOCK=1024,
        )
        return out
