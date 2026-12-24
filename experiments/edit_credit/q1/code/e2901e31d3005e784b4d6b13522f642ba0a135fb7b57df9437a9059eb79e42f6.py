import torch
import triton
import triton.language as tl


@triton.jit
def _floor_max_atomic(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    # One launch, many programs. Each program floor+max-reduces its own tile and
    # publishes the partial maximum into the scalar OUT via atomic_max. OUT is
    # pre-initialised to the dtype minimum so the first writer establishes it.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xv = tl.load(X + offs, mask=mask)
    xvf = tl.floor(xv)
    xvf = tl.where(mask, xvf, float("-inf"))
    pm = tl.max(xvf, 0)
    tl.atomic_max(OUT, pm)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        # scalar accumulator pre-seeded to the representable minimum so that
        # atomic_max composes correctly across programs.
        out = torch.full((), float("-inf"), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1024
        nprog = triton.cdiv(n_elements, BLOCK_SIZE)
        # keep program count within the safe launch bound
        nprog_cap = 65535
        if nprog > nprog_cap:
            nprog = nprog_cap
            BLOCK_SIZE = triton.cdiv(n_elements, nprog)
            BLOCK_SIZE = triton.next_power_of_2(BLOCK_SIZE)

        _floor_max_atomic[(nprog,)](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
