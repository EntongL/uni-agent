import torch
import triton
import triton.language as tl


@triton.jit
def _flip_clip_kernel(x_ptr, out_ptr, shape0, shape1, shape2, shape3,
                       BLOCK: tl.constexpr):
    # total elements
    total = shape0 * shape1 * shape2 * shape3
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    # linear index in output space -> compute flipped source index
    # output index o corresponds to input index flip over [0,1]
    # o = (((i0)*shape1 + i1)*shape2 + i2)*shape3 + i3
    # flipped: i0' = shape0-1-i0, i1' = shape1-1-i1
    # src linear = (((shape0-1-i0)*shape1 + (shape1-1-i1))*shape2 + i2)*shape3 + i3
    i3 = offs % shape3
    tmp = offs // shape3
    i2 = tmp % shape2
    tmp = tmp // shape2
    i1 = tmp % shape1
    i0 = tmp // shape1
    src_i0 = shape0 - 1 - i0
    src_i1 = shape1 - 1 - i1
    src_linear = (((src_i0 * shape1) + src_i1) * shape2 + i2) * shape3 + i3
    val = tl.load(x_ptr + src_linear, mask=mask, other=0.0)
    val = tl.minimum(tl.maximum(val, -1.0), 1.0)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        # pad to 4D for indexing
        s0 = shape[0]
        s1 = shape[1]
        s2 = shape[2] if len(shape) > 2 else 1
        s3 = shape[3] if len(shape) > 3 else 1
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK = 128
        grid = ((total + BLOCK - 1) // BLOCK,)
        _flip_clip_kernel[grid](x, out, s0, s1, s2, s3, BLOCK=BLOCK)
        return out
