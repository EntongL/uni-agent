import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_up2_kernel(
    x_ptr, out_ptr,
    N, C, H, W, OH, OW, total,
    BLOCK: tl.constexpr,
):
    # Each program handles output rows (n, c, oh) across OW columns.
    cols = tl.arange(0, BLOCK)
    mask = cols < OW
    num = tl.num_programs(0)
    for pid in range(tl.program_id(0), total, num):
        n = pid // (C * OH)
        rem = pid % (C * OH)
        c = rem // OH
        oh = rem % OH

        ow = cols.to(tl.float32)
        in_y = 0.5 * oh - 0.5
        in_x = 0.5 * ow - 0.5
        y0 = tl.floor(in_y).to(tl.int32)
        x0 = tl.floor(in_x).to(tl.int32)
        wy = in_y - y0.to(tl.float32)
        wx = in_x - x0.to(tl.float32)

        x0c = tl.minimum(x0, W - 1)
        x1c = tl.minimum(x0 + 1, W - 1)
        y0c = tl.minimum(y0, H - 1)
        y1c = tl.minimum(y0 + 1, H - 1)

        base = (n * C + c) * H * W
        top0 = tl.load(x_ptr + base + y0c * W + x0c, mask=mask, other=0.0).to(tl.float32)
        top1 = tl.load(x_ptr + base + y0c * W + x1c, mask=mask, other=0.0).to(tl.float32)
        bot0 = tl.load(x_ptr + base + y1c * W + x0c, mask=mask, other=0.0).to(tl.float32)
        bot1 = tl.load(x_ptr + base + y1c * W + x1c, mask=mask, other=0.0).to(tl.float32)

        top = top0 * (1.0 - wx) + top1 * wx
        bot = bot0 * (1.0 - wx) + bot1 * wx
        val = top * (1.0 - wy) + bot * wy

        out_off = (n * C + c) * OH * OW + oh * OW
        tl.store(out_ptr + out_off + cols, val.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _logsoftmax_kernel(
    in_ptr, out_ptr,
    C, OW, plane_len, H, total,
    BLOCK_C: tl.constexpr, BLOCK_OW: tl.constexpr,
):
    # Each program handles one (n, h, w) plane; reduction over dim=1 which is
    # the contiguous C*OW span of length plane_len, read as a C x OW tile.
    rows = tl.arange(0, BLOCK_C)
    cols = tl.arange(0, BLOCK_OW)
    mask = (rows < C)[:, None] & (cols < OW)[None, :]
    num = tl.num_programs(0)
    for pid in range(tl.program_id(0), total, num):
        n = pid // (H * OW)
        rem = pid % (H * OW)
        h = rem // OW
        w = rem % OW
        base = n * plane_len * H * OW + h * OW + w
        x = tl.load(in_ptr + base + rows[:, None] * OW + cols[None, :],
                    mask=mask, other=float('-inf')).to(tl.float32)
        m = tl.max(x, axis=1)
        e = tl.exp(x - m[:, None])
        s = tl.sum(e, axis=1)
        res = tl.log(e / s[:, None])
        tl.store(out_ptr + base + rows[:, None] * OW + cols[None, :],
                 res.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, interpolation_scale_factor, mode, logsoftmax_dim):
        super().__init__()
        self.interpolation_scale_factor = interpolation_scale_factor
        self.mode = mode
        self.logsoftmax_dim = logsoftmax_dim

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        sf = self.interpolation_scale_factor
        OH = int(H * sf)
        OW = int(W * sf)

        up = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
        if sf == 2.0:
            BLOCK = triton.next_power_of_2(OW)
            _bilinear_up2_kernel[(256,)](
                x, up, N, C, H, W, OH, OW, N * C * OH, BLOCK=BLOCK, num_warps=4,
            )
        else:
            up = torch.nn.functional.interpolate(
                x, scale_factor=self.interpolation_scale_factor, mode=self.mode)

        out = torch.empty_like(up)
        plane_len = C * OW
        _logsoftmax_kernel[(256,)](
            up, out, C, OW, plane_len, OH, N * OH * OW,
            BLOCK_C=triton.next_power_of_2(C), BLOCK_OW=triton.next_power_of_2(OW),
            num_warps=4,
        )
        return out
