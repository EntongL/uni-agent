import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clone_repeat_interleave_kernel(
    x_ptr,
    out_ptr,
    x_numel,   # number of elements in the input tensor
    r,         # repeat factor (2)
    BLOCK_SIZE: tl.constexpr,
):
    # NPU "repeat_interleave": nearest-neighbour upsample by factor r along the
    # leading (outermost) axis.  The output tensor keeps the same shape as the
    # input (same number of elements); the r consecutive output positions that
    # share the same upsampled coordinate all take the value of the nearest
    # input element.  On a contiguous row-major tensor, nearest-neighbour
    # upsample maps output flat index j to input flat index j // r.  Values are
    # copied bit-exactly in the original dtype (no arithmetic), so the operator
    # is reproduced exactly.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = x_numel
    mask = offs < total

    src = offs // r
    val = tl.load(x_ptr + src, mask=mask)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        r = int(self.repeat_times)
        x = x.contiguous()
        out = torch.empty_like(x)  # same shape/dtype/device as the input
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _clone_repeat_interleave_kernel[grid](
            x, out, total, r, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
