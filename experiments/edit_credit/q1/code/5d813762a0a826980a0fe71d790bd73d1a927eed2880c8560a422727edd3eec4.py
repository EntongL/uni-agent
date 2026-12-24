import torch
import triton
import triton.language as tl


@triton.jit
def _floor_max_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    # Each program handles a disjoint range of elements, computes local floor-max,
    # then atomically combines into OUT (initialized to -inf).
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    x = tl.floor(x)
    # masked-out lanes should not influence max; set to -inf
    x = tl.where(mask, x, float("-inf"))
    m = tl.max(x, 0)
    tl.atomic_max(OUT, m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.full((1,), float("-inf"), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1024
        # number of programs to cover n_elements with BLOCK_SIZE each
        nprog = triton.cdiv(n_elements, BLOCK_SIZE)
        # cap grid to avoid huge program counts; loop inside if needed not required here
        _floor_max_kernel[(nprog,)](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        # return 0-dim scalar like torch.max(x)
        return out[0]
