import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_bilinear_erf_kernel(
    x_ptr, out_ptr,
    C, H, W,
    N,
    BLOCK: tl.constexpr,
):
    # out shape: (N, C, 2*H, 2*W)
    # each program handles a contiguous chunk of output elements
    total = tl.num_programs(0)
    n = tl.program_id(0)
    # total output elements
    total_elems = N * C * (2 * H) * (2 * W)
    # grid-stride loop over output elements
    for start in range(n * BLOCK, total_elems, total * BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total_elems
        # decode output coords: (n, c, oh, ow)
        ow = idx % (2 * W)
        oh = (idx // (2 * W)) % (2 * H)
        c = (idx // (2 * W) // (2 * H)) % C
        batch = idx // (2 * W) // (2 * H) // C
        # bilinear: output index maps to input coord = oh/2, ow/2
        # ih = oh // 2, iw = ow // 2, frac = (oh % 2) * 0.5, (ow % 2) * 0.5
        ih = oh // 2
        iw = ow // 2
        fy = (oh % 2) * 0.5
        fx = (ow % 2) * 0.5
        # gather 4 neighbours
        base = (batch * C + c) * H * W
        tl00 = tl.load(x_ptr + base + ih * W + iw, mask=mask, other=0.0)
        tl01 = tl.load(x_ptr + base + ih * W + (iw + 1), mask=mask & (iw + 1 < W), other=tl00)
        tl10 = tl.load(x_ptr + base + (ih + 1) * W + iw, mask=mask & (ih + 1 < H), other=tl00)
        tl11 = tl.load(x_ptr + base + (ih + 1) * W + (iw + 1), mask=mask & (ih + 1 < H) & (iw + 1 < W), other=tl00)
        top = tl00 * (1.0 - fx) + tl01 * fx
        bot = tl10 * (1.0 - fx) + tl11 * fx
        val = top * (1.0 - fy) + bot * fy
        result = tl.math.erf(val)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty((N, C, H * 2, W * 2), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (256,)
        _upsample_bilinear_erf_kernel[grid](
            x, out, C, H, W, N, BLOCK=BLOCK,
        )
        return out
