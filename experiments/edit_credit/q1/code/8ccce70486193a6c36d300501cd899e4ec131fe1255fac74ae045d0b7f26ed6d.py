import torch
import triton
import triton.language as tl


@triton.jit
def _fused_pool2d_kernel(
    x_ptr,
    out_ptr,
    B, C, H, W,
    H_OUT, W_OUT,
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

    # Pooled value P(p) = max over 2x2 input window starting at input (2p, 2p).
    # out(h, w) = (1/4) * sum over ph in {h, h+1}, pw in {w, w+1} of P(ph, pw).
    # The union of the 4 P windows is a 4x4 input tile starting at (4h, 4w).
    ph = pid_h + offs_h[:, None]
    pw = pid_w + offs_w[None, :]
    mask = (ph < H_OUT) & (pw < W_OUT)

    a00 = tl.load(base + (4 * ph + 0) * W + (4 * pw + 0), mask=mask, other=float("-inf"))
    a01 = tl.load(base + (4 * ph + 0) * W + (4 * pw + 1), mask=mask, other=float("-inf"))
    a10 = tl.load(base + (4 * ph + 1) * W + (4 * pw + 0), mask=mask, other=float("-inf"))
    a11 = tl.load(base + (4 * ph + 1) * W + (4 * pw + 1), mask=mask, other=float("-inf"))
    p00 = tl.maximum(tl.maximum(a00, a01), tl.maximum(a10, a11))

    b00 = tl.load(base + (4 * ph + 0) * W + (4 * pw + 2), mask=mask, other=float("-inf"))
    b01 = tl.load(base + (4 * ph + 0) * W + (4 * pw + 3), mask=mask, other=float("-inf"))
    b10 = tl.load(base + (4 * ph + 1) * W + (4 * pw + 2), mask=mask, other=float("-inf"))
    b11 = tl.load(base + (4 * ph + 1) * W + (4 * pw + 3), mask=mask, other=float("-inf"))
    p01 = tl.maximum(tl.maximum(b00, b01), tl.maximum(b10, b11))

    c00 = tl.load(base + (4 * ph + 2) * W + (4 * pw + 0), mask=mask, other=float("-inf"))
    c01 = tl.load(base + (4 * ph + 2) * W + (4 * pw + 1), mask=mask, other=float("-inf"))
    c10 = tl.load(base + (4 * ph + 3) * W + (4 * pw + 0), mask=mask, other=float("-inf"))
    c11 = tl.load(base + (4 * ph + 3) * W + (4 * pw + 1), mask=mask, other=float("-inf"))
    p10 = tl.maximum(tl.maximum(c00, c01), tl.maximum(c10, c11))

    d00 = tl.load(base + (4 * ph + 2) * W + (4 * pw + 2), mask=mask, other=float("-inf"))
    d01 = tl.load(base + (4 * ph + 2) * W + (4 * pw + 3), mask=mask, other=float("-inf"))
    d10 = tl.load(base + (4 * ph + 3) * W + (4 * pw + 2), mask=mask, other=float("-inf"))
    d11 = tl.load(base + (4 * ph + 3) * W + (4 * pw + 3), mask=mask, other=float("-inf"))
    p11 = tl.maximum(tl.maximum(d00, d01), tl.maximum(d10, d11))

    val = (p00 + p01 + p10 + p11) * 0.25

    out_base = out_ptr + (pid_b * C + pid_c) * H_OUT * W_OUT
    tl.store(out_base + ph * W_OUT + pw, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        H_OUT = H // 4
        W_OUT = W // 4
        x = x.contiguous()
        out = torch.empty((B, C, H_OUT, W_OUT), device=x.device, dtype=x.dtype)

        grid = (triton.cdiv(H_OUT, 8), triton.cdiv(W_OUT, 8), B * C)
        _fused_pool2d_kernel[grid](x, out, B, C, H, W, H_OUT, W_OUT, 8, 8)
        return out
