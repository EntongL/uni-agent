import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_kernel(
    x_ptr, out_ptr,
    N, C, H, W, OH, OW,
    kh, kw, sh, sw, ph, pw, dh, dw,
    TOTAL,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for idx in range(pid, TOTAL, num_progs):
        ow = idx % OW
        tmp = idx // OW
        oh = tmp % OH
        c = tmp // OH
        n = tmp // C

        ih0 = oh * sh - ph
        iw0 = ow * sw - pw

        h_off = tl.arange(0, BLOCK_H)
        w_off = tl.arange(0, BLOCK_W)
        h_idx = ih0 + h_off * dh
        w_idx = iw0 + w_off * dw

        h_mask = (h_off < kh) & (h_idx >= 0) & (h_idx < H)
        w_mask = (w_off < kw) & (w_idx >= 0) & (w_idx < W)
        mask = h_mask[:, None] & w_mask[None, :]

        base = x_ptr + (n * C + c) * H * W
        ptrs = base + h_idx[:, None] * W + w_idx[None, :]
        vals = tl.load(ptrs, mask=mask, other=float('-inf'))
        result = tl.max(vals)
        tl.store(out_ptr + (n * C + c) * OH * OW + oh * OW + ow, result)


def _maxpool2d(x, kernel_size, stride, padding, dilation):
    kh, kw = kernel_size
    sh, sw = (stride, stride) if isinstance(stride, int) else stride
    ph, pw = padding
    dh, dw = dilation
    N, C, H, W = x.shape
    OH = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    OW = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
    TOTAL = N * C * OH * OW
    grid = (256,)
    _maxpool2d_kernel[grid](
        x, out, N, C, H, W, OH, OW,
        kh, kw, sh, sw, ph, pw, dh, dw,
        TOTAL,
        BLOCK_H=kh, BLOCK_W=kw,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride=1, padding=(0, 0), dilation=(1, 1)):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _maxpool2d(x, self.kernel_size, self.stride, self.padding, self.dilation)
