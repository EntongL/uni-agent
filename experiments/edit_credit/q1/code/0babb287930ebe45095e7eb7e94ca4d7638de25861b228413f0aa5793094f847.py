import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_eq_masked_fill_kernel(
    x_ptr,
    out_ptr,
    mask_value,
    # original 4-D input shape
    N, C, H, W,
    # output 3-D shape (after removing SQUEEZE_DIM)
    o0, o1, o2,
    SQUEEZE_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    total = o0 * o1 * o2
    num_prog = tl.num_programs(0)
    pid = tl.program_id(0)

    inner = o1 * o2
    mid = o2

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
        orig_shape = list(x.shape)
        N, C, H, W = orig_shape
        dim = self.dim
        if dim < 0:
            dim += len(orig_shape)

        # Output shape after squeezing `dim`.
        out_shape = orig_shape[:dim] + orig_shape[dim + 1:]
        o0, o1, o2 = out_shape
        out3d = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        BLOCK = 1024
        grid = (256,)
        _squeeze_eq_masked_fill_kernel[grid](
            x,
            out3d,
            self.mask_value,
            N, C, H, W,
            o0, o1, o2,
            SQUEEZE_DIM=dim,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out3d
