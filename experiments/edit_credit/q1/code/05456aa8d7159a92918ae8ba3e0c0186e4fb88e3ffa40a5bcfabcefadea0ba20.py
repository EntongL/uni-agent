import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    BLOCK_C: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # each program handles a tile of channels for a single (n, h, w) output pixel
    pid_n = tl.program_id(0)
    pid_hw = tl.program_id(1)
    pid_c = tl.program_id(2)

    Hout = H // 2
    Wout = W // 2
    hw = pid_hw
    h = hw // Wout
    w = hw % Wout

    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = offs_c < C

    base = pid_n * C * H * W

    h0 = 2 * h
    w0 = 2 * w

    ptr00 = x_ptr + base + offs_c[:, None] * H * W + (h0) * W + (w0)
    ptr01 = x_ptr + base + offs_c[:, None] * H * W + (h0) * W + (w0 + 1)
    ptr10 = x_ptr + base + offs_c[:, None] * H * W + (h0 + 1) * W + (w0)
    ptr11 = x_ptr + base + offs_c[:, None] * H * W + (h0 + 1) * W + (w0 + 1)

    v00 = tl.load(ptr00, mask=c_mask[:, None], other=float("-inf"))
    v01 = tl.load(ptr01, mask=c_mask[:, None], other=float("-inf"))
    v10 = tl.load(ptr10, mask=c_mask[:, None], other=float("-inf"))
    v11 = tl.load(ptr11, mask=c_mask[:, None], other=float("-inf"))

    m = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))

    out_base = pid_n * C * Hout * Wout
    optr = out_ptr + out_base + offs_c * Hout * Wout + h * Wout + w
    tl.store(optr, m, mask=c_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        Hout = H // 2
        Wout = W // 2
        out = torch.empty((N, C, Hout, Wout), device=x.device, dtype=x.dtype)

        BLOCK_C = 32
        grid = (N, Hout * Wout, triton.cdiv(C, BLOCK_C))
        _maxpool2d_kernel[grid](
            x, out, N, C, H, W,
            BLOCK_C=BLOCK_C, BLOCK_H=1,
        )
        return out
