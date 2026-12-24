import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(
    x_ptr, out_ptr,
    N,
    clip_value,
    # source (clipped) input shape/strides
    src_shape0, src_shape1,
    src_str0, src_str1,
    # output shape/strides (3 * N)
    out_shape0, out_shape1, out_shape2,
    out_str0, out_str1, out_str2,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    o0 = offs // out_shape1
    rem = offs - o0 * out_shape1
    o1 = rem // out_shape2
    o2 = rem - o1 * out_shape2

    # source index = output index with the stack dim removed
    if out_shape0 == 3:
        s0 = o1
        s1 = o2
    elif out_shape1 == 3:
        s0 = o0
        s1 = o2
    else:
        s0 = o0
        s1 = o1

    src_off = s0 * src_str0 + s1 * src_str1
    val = tl.load(x_ptr + src_off, mask=mask)
    val = tl.minimum(tl.maximum(val, -clip_value), clip_value)

    out_off = o0 * out_str0 + o1 * out_str1 + o2 * out_str2
    tl.store(out_ptr + out_off, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        if self.stack_dimension == 0:
            out = torch.empty((3, x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device)
        elif self.stack_dimension == 1:
            out = torch.empty((x.shape[0], 3, x.shape[1]), dtype=x.dtype, device=x.device)
        else:
            out = torch.empty((x.shape[0], x.shape[1], 3), dtype=x.dtype, device=x.device)

        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)

        shp = list(x.shape)
        outshp = list(out.shape)
        s = x.stride()
        o = out.stride()

        _clip_stack_kernel[grid](
            x, out, N,
            self.clip_value,
            shp[0], shp[1],
            s[0], s[1],
            outshp[0], outshp[1], outshp[2],
            o[0], o[1], o[2],
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
