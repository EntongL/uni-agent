import torch
import triton
import triton.language as tl


@triton.jit
def _maxavg_kernel(X, Y,
                   B, C, H, W,
                   Hm, Wm,
                   Hf, Wf,
                   BLOCK_M: tl.constexpr,
                   BLOCK_W: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_b = tl.program_id(2)

    # output tile indices
    om = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    ow = tl.arange(0, BLOCK_W)

    om_mask = om < Hf
    ow_mask = ow < Wf

    # intermediate max-pooled coords
    im0 = om * 4
    im1 = im0 + 2
    iw0 = ow * 4
    iw1 = iw0 + 2

    x_base = X + pid_b * C * H * W + pid_c * H * W

    # ---- stage 1: max_pool2d(kernel=2, stride=2) ----
    # 4 loads per (im, iw); each covers a 2x2 window
    x0 = tl.load(x_base + im0[:, None] * W + iw0[None, :],
                 mask=om_mask[:, None] & ow_mask[None, :], other=float('-inf'))
    x1 = tl.load(x_base + (im0 + 1)[:, None] * W + iw0[None, :],
                 mask=om_mask[:, None] & ow_mask[None, :], other=float('-inf'))
    x2 = tl.load(x_base + im0[:, None] * W + (iw0 + 1)[None, :],
                 mask=om_mask[:, None] & ow_mask[None, :], other=float('-inf'))
    x3 = tl.load(x_base + (im0 + 1)[:, None] * W + (iw0 + 1)[None, :],
                 mask=om_mask[:, None] & ow_mask[None, :], other=float('-inf'))
    mx = tl.max(tl.max(x0, x1), tl.max(x2, x3))  # [BLOCK_M, BLOCK_W]

    # ---- stage 2: avg_pool2d(kernel=2, stride=2) over mx ----
    # 4 adjacent max-pooled values
    y0 = tl.load(x_base + im0[:, None] * W + iw0[None, :],
                 mask=om_mask[:, None] & ow_mask[None, :], other=0.0)
    y1 = tl.load(x_base + im0[:, None] * W + iw1[None, :],
                 mask=om_mask[:, None] & ow_mask[None, :], other=0.0)
    y2 = tl.load(x_base + im1[:, None] * W + iw0[None, :],
                 mask=om_mask[:, None] & ow_mask[None, :], other=0.0)
    y3 = tl.load(x_base + im1[:, None] * W + iw1[None, :],
                 mask=om_mask[:, None] & ow_mask[None, :], other=0.0)

    avg = (y0 + y1 + y2 + y3) * 0.25  # [BLOCK_M, BLOCK_W]

    # ---- store to Y ----
    y_base = Y + pid_b * C * Hf * Wf + pid_c * Hf * Wf
    tl.store(y_base + om[:, None] * Wf + ow[None, :],
             avg,
             mask=om_mask[:, None] & ow_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        Hm, Wm = H // 2, W // 2
        Hf, Wf = Hm // 2, Wm // 2
        x = x.contiguous()
        y = torch.empty((B, C, Hf, Wf), device=x.device, dtype=x.dtype)

        BLOCK_M = 8
        BLOCK_W = 8
        grid = (triton.cdiv(Hf, BLOCK_M), C, B)
        _maxavg_kernel[grid](
            x, y, B, C, H, W, Hm, Wm, Hf, Wf,
            BLOCK_M=BLOCK_M, BLOCK_W=BLOCK_W,
        )
        return y
