import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_log2_kernel(
    Xp, Yp, Op,
    z_val,
    total_elements,
    BLOCK_SIZE: tl.constexpr,
):
    # Fixed-grid elementwise over flattened tensor: log2(min(x, y) + z)
    pid0 = tl.program_id(0)
    nprog = tl.num_programs(0)

    base = pid0 * BLOCK_SIZE
    # Each program loops over strided tiles to cover the whole tensor.
    tile_step = nprog * BLOCK_SIZE
    for t in tl.range(0, (total_elements - base + tile_step - 1) // tile_step):
        offs = base + t * tile_step + tl.arange(0, BLOCK_SIZE)
        mask = offs < total_elements
        xv = tl.load(Xp + offs, mask=mask)
        yv = tl.load(Yp + offs, mask=mask)
        mn = tl.minimum(xv, yv)
        out = tl.log2(mn + z_val)
        tl.store(Op + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, z):
        # z is a python scalar (float). Keep computation in Triton.
        if isinstance(z, torch.Tensor):
            z_val = float(z.detach().item())
        else:
            z_val = float(z)

        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x)

        total_elements = x.numel()

        BLOCK_SIZE = 1024
        NUM_PROGS = 256

        grid = (NUM_PROGS,)
        _min_log2_kernel[grid](
            x, y, out,
            z_val,
            total_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
