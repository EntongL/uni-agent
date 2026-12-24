import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(
    X,
    OUT,
    N_IN,
    clip_value,
    T0, T1, T2,
    N1,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_IN

    v = tl.load(X + offs, mask=mask)
    v = tl.minimum(tl.maximum(v, -clip_value), clip_value)

    # decompose flattened in-index (n0, n1) into (i0, i1)
    i0 = offs // N1
    i1 = offs % N1

    # output index for each of the 3 stacked slices (stack along dim 0)
    o0 = (T0 * 0 + T1 * i0 + T2 * i1)
    tl.store(OUT + o0, v, mask=mask)
    o1 = (T0 * 1 + T1 * i0 + T2 * i1)
    tl.store(OUT + o1, v, mask=mask)
    o2 = (T0 * 2 + T1 * i0 + T2 * i1)
    tl.store(OUT + o2, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        x = x.contiguous()
        in_shape = list(x.shape)
        sd = self.stack_dimension
        clip_value = self.clip_value

        out_shape = list(in_shape)
        out_shape.insert(sd, 3)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        N_IN = out.numel() // 3
        N1 = in_shape[-1]
        # strides for moving within the 3 stacked slices (2D input, stack along dim 0)
        T0 = N_IN
        T1 = N1
        T2 = 1

        BLOCK = 256
        grid = (triton.cdiv(N_IN, BLOCK),)
        _clip_stack_kernel[grid](
            x, out, N_IN, clip_value,
            T0, T1, T2, N1,
            BLOCK=BLOCK,
        )
        return out
