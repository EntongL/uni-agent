import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_tanh_kernel(x0_ptr, x1_ptr, x2_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    # Layout: out has shape (3, N) contiguous. Element (k, i) -> k*N + i.
    for start in range(pid * BLOCK, N, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        v0 = tl.load(x0_ptr + offs, mask=mask)
        v1 = tl.load(x1_ptr + offs, mask=mask)
        v2 = tl.load(x2_ptr + offs, mask=mask)
        t0 = tl.math.tanh(v0)
        t1 = tl.math.tanh(v1)
        t2 = tl.math.tanh(v2)
        tl.store(out_ptr + offs, t0, mask=mask)
        tl.store(out_ptr + N + offs, t1, mask=mask)
        tl.store(out_ptr + 2 * N + offs, t2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()

    def forward(self, *inputs):
        x0 = inputs[0]
        x1 = inputs[1]
        x2 = inputs[2]
        N = x0.numel()
        out = torch.empty((3,) + tuple(x0.shape), device=x0.device, dtype=x0.dtype)
        BLOCK = 1024
        grid = (256,)
        _stack_tanh_kernel[grid](x0, x1, x2, out, N, BLOCK=BLOCK)
        return out
