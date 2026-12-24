import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _affine_grid_kernel(
    theta_ptr, out_ptr,
    N, H, W,
    scale, align_corners,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # output layout: [N, H, W, 2]
    total = N * H * W * 2
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    idx = tl.minimum(offs, total - 1)

    c = idx % 2
    w = (idx // 2) % W
    h = (idx // (2 * W)) % H
    n = idx // (2 * W * H)

    if align_corners:
        if H > 1:
            y = 2.0 * h.to(tl.float32) / (H - 1) - 1.0
        else:
            y = tl.zeros([BLOCK], dtype=tl.float32)
        if W > 1:
            x = 2.0 * w.to(tl.float32) / (W - 1) - 1.0
        else:
            x = tl.zeros([BLOCK], dtype=tl.float32)
    else:
        y = 2.0 * (h.to(tl.float32) + 0.5) / H - 1.0
        x = 2.0 * (w.to(tl.float32) + 0.5) / W - 1.0

    # c==0 -> x_out from theta row 0 ; c==1 -> y_out from theta row 1
    base = (n * 2 + c) * 3
    a = tl.load(theta_ptr + base + 0)
    b = tl.load(theta_ptr + base + 1)
    d = tl.load(theta_ptr + base + 2)

    val = a * x + b * y + d
    val = val * scale
    tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size, scale, align_corners):
        super().__init__()
        self.size = size
        self.scale = scale
        self.align_corners = align_corners

    def forward(self, theta):
        N, _, _ = theta.shape
        H = self.size[2]
        W = self.size[3]
        out = torch.empty((N, H, W, 2), dtype=theta.dtype, device=theta.device)
        total = N * H * W * 2
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _affine_grid_kernel[grid](
            theta, out, N, H, W,
            self.scale, self.align_corners,
            BLOCK=BLOCK,
        )
        return out
