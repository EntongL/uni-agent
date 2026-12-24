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
    total = N * 2 * H * W
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    idx = tl.minimum(offs, total - 1)

    w = idx % W
    h = (idx // W) % H
    plane = (idx // (W * H)) % 2
    n = idx // (W * H) // 2

    # theta: [N, 2, 3]; row plane of n
    base = (n * 2 + plane) * 3
    a = tl.load(theta_ptr + base + 0)
    b = tl.load(theta_ptr + base + 1)
    c = tl.load(theta_ptr + base + 2)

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

    val = a * x + b * y + c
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
        out = torch.empty((N, 2, H, W), dtype=theta.dtype, device=theta.device)
        total = N * 2 * H * W
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _affine_grid_kernel[grid](
            theta, out, N, H, W,
            self.scale, self.align_corners,
            BLOCK=BLOCK,
        )
        return out
