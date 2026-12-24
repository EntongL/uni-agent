import torch
import triton
import triton.language as tl


@triton.jit
def _flip_clip_kernel(x_ptr, out_ptr, n0, n1, n2, n3,
                      BLOCK_SIZE: tl.constexpr):
    # x is contiguous (n0, n1, n2, n3). torch.flip(x, [0, 1]) reverses dims 0
    # and 1. For output element with dims (a, b, c, d):
    #   x_src = x[n0-1-a, n1-1-b, c, d]
    # Using contiguous linear indices we express the source offset directly.
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = n0 * n1 * n2 * n3
    mask = offs < total

    # decompose output linear index into (a, b, c, d)
    d = offs % n3
    tmp = offs // n3
    c = tmp % n2
    tmp = tmp // n2
    b = tmp % n1
    a = tmp // n1

    a_src = n0 - 1 - a
    b_src = n1 - 1 - b
    # contiguous source linear index for (a_src, b_src, c, d)
    src = ((a_src * n1 + b_src) * n2 + c) * n3 + d

    val = tl.load(x_ptr + src, mask=mask)
    val = tl.minimum(tl.maximum(val, -1.0), 1.0)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n0, n1, n2, n3 = x.shape
        out = torch.empty_like(x)
        numel = n0 * n1 * n2 * n3
        BLOCK_SIZE = 256
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _flip_clip_kernel[grid](x, out, n0, n1, n2, n3, BLOCK_SIZE=BLOCK_SIZE)
        return out
