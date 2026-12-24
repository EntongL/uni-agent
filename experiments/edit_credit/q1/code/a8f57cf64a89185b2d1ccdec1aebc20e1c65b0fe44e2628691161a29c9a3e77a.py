import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_erf_kernel(x_ptr, out_ptr, N, C, H, W, scale,
                         BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # out shape: (N, C, H*scale, W*scale)
    # iterate over output elements
    out_h = H * scale
    out_w = W * scale
    total = N * C * out_h * out_w
    # each program handles a chunk
    for base in range(0, total, BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total
        ow = idx % out_w
        tmp = idx // out_w
        oh = tmp % out_h
        nc = tmp // out_h
        c = nc % C
        n = nc // C
        # bilinear: source coord
        sx = (ow - 0.5) / scale + 0.5
        sy = (oh - 0.5) / scale + 0.5
        x0 = tl.minimum(tl.floor(sx).to(tl.int32), W - 1)
        y0 = tl.minimum(tl.floor(sy).to(tl.int32), H - 1)
        x1 = tl.minimum(x0 + 1, W - 1)
        y1 = tl.minimum(y0 + 1, H - 1)
        fx = sx - x0
        fy = sy - y0
        base_off = (n * C + c) * H * W
        v00 = tl.load(x_ptr + base_off + y0 * W + x0, mask=mask, other=0.0)
        v01 = tl.load(x_ptr + base_off + y0 * W + x1, mask=mask, other=0.0)
        v10 = tl.load(x_ptr + base_off + y1 * W + x0, mask=mask, other=0.0)
        v11 = tl.load(x_ptr + base_off + y1 * W + x1, mask=mask, other=0.0)
        top = v00 * (1 - fx) + v01 * fx
        bot = v10 * (1 - fx) + v11 * fx
        val = top * (1 - fy) + bot * fy
        res = tl.erf(val)
        tl.store(out_ptr + idx, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        N, C, H, W = x.shape
        scale = self.scale_factor
        out_h = int(H * scale)
        out_w = int(W * scale)
        out = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)
        total = N * C * out_h * out_w
        BLOCK = 1024
        grid = (256,)
        _upsample_erf_kernel[grid](
            x, out, N, C, H, W, scale, BLOCK=BLOCK,
            num_warps=4,
        )
        return out
