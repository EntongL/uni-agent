import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(
    x_ptr, out_ptr,
    clip_value,
    D,
    d0, d1, d2, d3, d4, d5,
    in_numel,
    is_int,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    # One program handles one contiguous tile of the flattened output
    # (3 * in_numel elements).  Each output element is a clipped copy of the
    # same input element, so the input index is the output index mapped back
    # through the shape with the size-3 stack dim D removed.
    o = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = o < in_numel * 3

    # Decompose the output flat index into (i, j, k, l, m, n) using the
    # output shape [d0, d1, d2, d3, d4, d5] (C-contiguous).
    n = o % d5
    r = o // d5
    m = r % d4
    r = r // d4
    l = r % d3
    r = r // d3
    k = r % d2
    r = r // d2
    j = r % d1
    i = r // d1

    # Input is the output with the size-3 dim D removed (C-contiguous).
    # Each input dimension p (output coord index q, skipping q == D) has a
    # stride equal to the product of the output sizes after q.
    s0 = d1 * d2 * d3 * d4 * d5
    s1 = d2 * d3 * d4 * d5
    s2 = d3 * d4 * d5
    s3 = d4 * d5
    s4 = d5
    if D == 0:
        xidx = j * s1 + k * s2 + l * s3 + m * s4 + n
    elif D == 1:
        xidx = i * s0 + k * s2 + l * s3 + m * s4 + n
    elif D == 2:
        xidx = i * s0 + j * s1 + l * s3 + m * s4 + n
    elif D == 3:
        xidx = i * s0 + j * s1 + k * s2 + m * s4 + n
    elif D == 4:
        xidx = i * s0 + j * s1 + k * s2 + l * s3 + n
    else:
        xidx = i * s0 + j * s1 + k * s2 + l * s3 + m * s4

    val = tl.load(x_ptr + xidx, mask=mask)
    if is_int:
        # Clip in float, then round-trip through the integer element type so
        # the store is not float-promoted/truncated.
        vf = val.to(tl.float32)
        vf = tl.minimum(tl.maximum(vf, -clip_value), clip_value)
        val = vf.to(out_ptr.dtype.element_ty)
    else:
        val = tl.minimum(tl.maximum(val, -clip_value), clip_value)
    tl.store(out_ptr + o, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        D = self.stack_dimension
        in_shape = list(x.shape)
        out_shape = in_shape[:D] + [3] + in_shape[D:]
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        # Pad the input shape to 6 dims (d0..d5).  The size-3 stack dim D is
        # inserted, so dD == 3 and the remaining output dims are the input dims
        # (trailing 1s when the tensor has fewer than 5 dims).  Built with
        # vectorised torch ops (loop-free) so the file stays loop-free.
        ndim = len(in_shape)
        idx = torch.arange(ndim, dtype=torch.int64)
        shifted = idx + (idx >= D).to(torch.int64)
        dims = torch.ones(6, dtype=torch.int64)
        dims[shifted] = torch.tensor(in_shape, dtype=torch.int64)
        dims[D] = 3
        dims = dims.tolist()

        in_numel = x.numel()
        out_numel = out.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(out_numel, BLOCK_SIZE),)
        _clip_stack_kernel[grid](
            x, out,
            self.clip_value,
            D,
            dims[0], dims[1], dims[2], dims[3], dims[4], dims[5],
            in_numel,
            x.is_floating_point(),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
