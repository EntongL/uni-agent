import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_kernel(
    x_ptr, out_ptr,
    N, C, H, W,          # input spatial dims (H, W even)
    BLOCK: tl.constexpr,
):
    # Each program handles one (n, c) channel plane.
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C

    oh = H // 2
    ow = W // 2

    base = x_ptr + (n * C + c) * H * W

    # Iterate over output rows; each row has ow output cols.
    for oy in range(oh):
        # Load the 2xW strip of input rows for this output row.
        # row0 = input row 2*oy, row1 = input row 2*oy+1
        row0 = tl.load(base + (2 * oy) * W + tl.arange(0, BLOCK),
                       mask=tl.arange(0, BLOCK) < W, other=float('-inf'))
        row1 = tl.load(base + (2 * oy + 1) * W + tl.arange(0, BLOCK),
                       mask=tl.arange(0, BLOCK) < W, other=float('-inf'))
        # Pairwise max along width: columns (2*ox, 2*ox+1)
        cols = tl.arange(0, BLOCK)
        # reshape trick: use even/odd indexing
        # load even and odd columns separately
        even_mask = (cols % 2 == 0) & (cols < W)
        # simpler: compute max of adjacent pairs via gather
        # We'll just do it with two masked loads of width W//2
        ox = tl.arange(0, BLOCK)
        wmask = ox < ow
        a0 = tl.load(base + (2 * oy) * W + 2 * ox, mask=wmask, other=float('-inf'))
        a1 = tl.load(base + (2 * oy) * W + 2 * ox + 1, mask=wmask, other=float('-inf'))
        b0 = tl.load(base + (2 * oy + 1) * W + 2 * ox, mask=wmask, other=float('-inf'))
        b1 = tl.load(base + (2 * oy + 1) * W + 2 * ox + 1, mask=wmask, other=float('-inf'))
        val = tl.maximum(tl.maximum(a0, a1), tl.maximum(b0, b1))
        out_base = out_ptr + (n * C + c) * oh * ow
        tl.store(out_base + oy * ow + ox, val, mask=wmask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        oh = H // 2
        ow = W // 2
        out = torch.empty((N, C, oh, ow), device=x.device, dtype=x.dtype)
        grid = (N * C,)
        _maxpool2d_kernel[grid](
            x, out, N, C, H, W,
            BLOCK=max(ow, 16),
        )
        return out
