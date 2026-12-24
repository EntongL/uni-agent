import torch
import torch.nn as nn
import triton
import triton.language as tl


# deg2rad(x) = x * (pi / 180). Constant kept at full precision; product accumulated in fp32.
# Must be a tl.constexpr to be referenceable inside the @triton.jit kernel.
_DEG2RAD = tl.constexpr(3.14159265358979323846264338327950288 / 180.0)


@triton.jit
def _mul_deg2rad_loop_kernel(
    x_ptr, y_ptr, out_ptr,
    H, W, C,
    nxy_total,   # N * C * H * W  (total output elements)
    y_HW,        # H * W, used to map output (n,c,h,w) -> y(n,0,h,w)
    num_tiles,   # total number of BLOCK tiles across the flattened output
    BLOCK_SIZE: tl.constexpr,
):
    start_pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for tile_id in tl.range(start_pid, num_tiles, npg):
        offs = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < nxy_total

        # Decompose flattened contiguous output index offs of shape (N, C, H, W):
        #   offs = ((n*C + c)*H + h)*W + w
        w = offs % W
        hw = offs // W
        h = hw % H
        nch = hw // H
        c = nch % C
        n = nch // C

        # x contiguous (N, C, H, W): x linear index == offs
        x_val = tl.load(x_ptr + offs, mask=mask)

        # y shape (N, 1, H, W): y_idx = n*y_HW + h*W + w   (y channel always 0)
        y_idx = n * y_HW + h * W + w
        y_val = tl.load(y_ptr + y_idx, mask=mask)

        prod = x_val * y_val
        DEG2RAD_FP32 = tl.full((), 3.141592653589793 / 180.0, dtype=tl.float32)
        res = (prod.to(tl.float32) * DEG2RAD_FP32).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        shape = x.shape
        assert len(shape) == 4, "expected 4D (N,C,H,W) activation"
        N, C, H, W = shape
        assert y.shape[-2] == H and y.shape[-1] == W, "spatial dims must match x"
        assert y.shape[1] == 1, "y channel dim must be 1 for broadcast"
        assert (y.shape[0] == N) or (y.shape[0] == 1), "y batch must broadcast to x"

        out = torch.empty_like(x)
        HW = H * W
        y_HW = HW
        nxy_total = N * C * HW

        BLOCK_SIZE = 1024
        num_tiles = triton.cdiv(nxy_total, BLOCK_SIZE)

        # Fixed program count of 256; tiles are distributed by striding with
        # tl.num_programs(0) inside the kernel (programs whose start stride is past
        # num_tiles simply no-op). Grid is a host constant, never a host-side min().
        NPROG = 256
        grid = (NPROG,)

        _mul_deg2rad_loop_kernel[grid](
            x, y, out,
            H, W, C,
            nxy_total, y_HW, num_tiles,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
