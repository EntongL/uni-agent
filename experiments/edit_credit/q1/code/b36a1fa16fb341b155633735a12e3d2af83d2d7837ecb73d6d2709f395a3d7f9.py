import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_eq_masked_fill_kernel(
    x_ptr,
    out_ptr,
    mask_value,
    # original shape (batch, channels, h, w); dim to squeeze
    N, C, H, W,
    SQUEEZE_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # After squeezing SQUEEZE_DIM (assumed size 1), the output is a
    # 3-D tensor. We compute output element counts per axis and flatten.
    # For dim 0: out shape (C, H, W)
    # For dim 1: out shape (N, H, W)
    # For dim 2: out shape (N, C, W)
    # For dim 3: out shape (N, C, H)
    if SQUEEZE_DIM == 0:
        d0, d1, d2 = C, H, W
    elif SQUEEZE_DIM == 1:
        d0, d1, d2 = N, H, W
    elif SQUEEZE_DIM == 2:
        d0, d1, d2 = N, C, W
    else:
        d0, d1, d2 = N, C, H

    total = d0 * d1 * d2
    num_prog = tl.num_programs(0)
    pid = tl.program_id(0)

    # Each program handles a chunk of the flattened output.
    # Compute linear offset -> (i0, i1, i2) and map back to input coords.
    # Input has size 1 along SQUEEZE_DIM, so the input index along that
    # axis is always 0.
    inner = d1 * d2
    mid = d2

    for base in range(pid * BLOCK, total, num_prog * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        valid = offs < total

        i0 = offs // inner
        i1 = (offs % inner) // mid
        i2 = offs % mid

        # Map output coords back to input coords (insert 0 at SQUEEZE_DIM).
        if SQUEEZE_DIM == 0:
            ix0 = 0
            ix1 = i0
            ix2 = i1
            ix3 = i2
        elif SQUEEZE_DIM == 1:
            ix0 = i0
            ix1 = 0
            ix2 = i1
            ix3 = i2
        elif SQUEEZE_DIM == 2:
            ix0 = i0
            ix1 = i1
            ix2 = 0
            ix3 = i2
        else:
            ix0 = i0
            ix1 = i1
            ix2 = i2
            ix3 = 0

        # Input linear offset for 4-D (N, C, H, W)
        in_off = ((ix0 * C + ix1) * H + ix2) * W + ix3

        x = tl.load(x_ptr + in_off, mask=valid, other=0.0)
        mask = tl.where(valid, x == mask_value, False)
        y = tl.where(mask, 0.0, x)
        tl.store(out_ptr + offs, y, mask=valid)


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value, dim):
        super().__init__()
        self.mask_value = mask_value
        self.dim = dim

    def forward(self, x):
        orig_shape = x.shape
        N, C, H, W = orig_shape
        out = torch.empty((N, C, H, W), device=x.device, dtype=x.dtype)
        # We'll write into a contiguous 3-D buffer; create it with the
        # squeezed shape then return it.
        if self.dim == 0:
            out_shape = (C, H, W)
        elif self.dim == 1:
            out_shape = (N, H, W)
        elif self.dim == 2:
            out_shape = (N, C, W)
        else:
            out_shape = (N, C, H)
        out3d = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        total = out3d.numel()
        BLOCK = 1024
        grid = (256,)
        _squeeze_eq_masked_fill_kernel[grid](
            x,
            out3d,
            self.mask_value,
            N, C, H, W,
            SQUEEZE_DIM=self.dim,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out3d
