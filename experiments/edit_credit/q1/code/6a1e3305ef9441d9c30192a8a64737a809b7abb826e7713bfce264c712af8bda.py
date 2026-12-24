import torch
import triton
import triton.language as tl


@triton.jit
def _max_pool2d_kernel(
    x_ptr,
    out_ptr,
    B, C, H, W,
    H2, W2,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_bc = tl.program_id(2)
    pid_b = pid_bc // C
    pid_c = pid_bc % C

    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)

    base = x_ptr + (pid_b * C + pid_c) * H * W

    # pooled(h, w) = max over input rows {2h, 2h+1}, cols {2w, 2w+1}
    ph = pid_h + offs_h[:, None]
    pw = pid_w + offs_w[None, :]
    mask = (ph < H2) & (pw < W2)

    v00 = tl.load(base + (2 * ph + 0) * W + (2 * pw + 0), mask=mask, other=float("-inf"))
    v01 = tl.load(base + (2 * ph + 0) * W + (2 * pw + 1), mask=mask, other=float("-inf"))
    v10 = tl.load(base + (2 * ph + 1) * W + (2 * pw + 0), mask=mask, other=float("-inf"))
    v11 = tl.load(base + (2 * ph + 1) * W + (2 * pw + 1), mask=mask, other=float("-inf"))

    m = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))

    out_base = out_ptr + (pid_b * C + pid_c) * H2 * W2
    tl.store(out_base + ph * W2 + pw, m, mask=mask)


@triton.jit
def _avg_pool2d_kernel(
    x_ptr,
    out_ptr,
    B, C, H, W,
    H2, W2,
    H3, W3,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_bc = tl.program_id(2)
    pid_b = pid_bc // C
    pid_c = pid_bc % C

    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)

    base = x_ptr + (pid_b * C + pid_c) * H * W

    # out(h, w) = mean over pooled rows {2h,2h+1}, cols {2w,2w+1}
    ph = pid_h + offs_h[:, None]
    pw = pid_w + offs_w[None, :]
    mask = (ph < H3) & (pw < W3)

    v00 = tl.load(base + (2 * ph + 0) * W2 + (2 * pw + 0), mask=mask, other=0.0)
    v01 = tl.load(base + (2 * ph + 0) * W2 + (2 * pw + 1), mask=mask, other=0.0)
    v10 = tl.load(base + (2 * ph + 1) * W2 + (2 * pw + 0), mask=mask, other=0.0)
    v11 = tl.load(base + (2 * ph + 1) * W2 + (2 * pw + 1), mask=mask, other=0.0)

    m = (v00 + v01 + v10 + v11) * 0.25

    out_base = out_ptr + (pid_b * C + pid_c) * H3 * W3
    tl.store(out_base + ph * W3 + pw, m, mask=mask)


def _pool2d_pytorch(x):
    import torch.nn.functional as F
    x = F.max_pool2d(x, kernel_size=2, stride=2)
    x = F.avg_pool2d(x, kernel_size=2, stride=2)
    return x


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        H2, W2 = H // 2, W // 2
        H3, W3 = H2 // 2, W2 // 2
        x = x.contiguous()
        pooled = torch.empty((B, C, H2, W2), device=x.device, dtype=x.dtype)
        out = torch.empty((B, C, H3, W3), device=x.device, dtype=x.dtype)

        _max_pool2d_kernel[(H2, W2, B * C)](x, pooled, B, C, H, W, H2, W2, 8, 8)
        _avg_pool2d_kernel[(H3, W3, B * C)](pooled, out, B, C, H2, W2, H3, W3, 8, 8)
        return out
