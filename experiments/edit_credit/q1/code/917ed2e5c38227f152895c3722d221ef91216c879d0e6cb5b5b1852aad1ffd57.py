import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_erf_kernel(x_ptr, out_ptr, C, H, W, out_h, out_w, scale,
                         num_planes, planes_per_prog,
                         BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    oh0 = (pid // (out_w // BLOCK_W)) * BLOCK_H
    ow0 = (pid % (out_w // BLOCK_W)) * BLOCK_W
    plane0 = pid // (out_h // BLOCK_H)

    oh = oh0 + tl.arange(0, BLOCK_H)
    ow = ow0 + tl.arange(0, BLOCK_W)
    sx = (ow - 0.5) / scale + 0.5
    sy = (oh - 0.5) / scale + 0.5
    x0 = tl.minimum(tl.floor(sx).to(tl.int32), W - 1)
    y0 = tl.minimum(tl.floor(sy).to(tl.int32), H - 1)
    x1 = tl.minimum(x0 + 1, W - 1)
    y1 = tl.minimum(y0 + 1, H - 1)
    fx = sx - x0
    fy = sy - y0

    for k in range(0, planes_per_prog):
        plane = plane0 + k * num_planes
        if plane < num_planes:
            n = plane // C
            c = plane % C
            base_off = (n * C + c) * H * W
            v00 = tl.load(x_ptr + base_off + y0[None, :] * W + x0[None, :])
            v01 = tl.load(x_ptr + base_off + y0[None, :] * W + x1[None, :])
            v10 = tl.load(x_ptr + base_off + y1[None, :] * W + x0[None, :])
            v11 = tl.load(x_ptr + base_off + y1[None, :] * W + x1[None, :])
            top = v00 * (1 - fx)[None, :] + v01 * fx[None, :]
            bot = v10 * (1 - fx)[None, :] + v11 * fx[None, :]
            val = top * (1 - fy)[:, None] + bot * fy[:, None]
            res = tl.erf(val)
            out_off = ((n * C + c) * out_h + oh[:, None]) * out_w + ow[None, :]
            tl.store(out_ptr + out_off, res)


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
        BLOCK_H = 32
        BLOCK_W = 32
        num_planes = N * C
        spatial_tiles = (out_h // BLOCK_H) * (out_w // BLOCK_W)
        grid = min(num_planes * spatial_tiles, 65536)
        planes_per_prog = num_planes // grid
        _upsample_erf_kernel[grid](
            x, out, C, H, W, out_h, out_w, scale, num_planes, planes_per_prog,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, num_warps=4,
        )
        return out
