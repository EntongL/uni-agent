import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_sigmoid_kernel(
    x_ptr, out_ptr,
    C, W, Wout,
    pad_l, pad_r,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < Wout
    c = offs // Wout
    w = offs % Wout
    src = w - pad_l
    valid = (src >= 0) & (src < W)
    xval = tl.load(x_ptr + c * W + src, mask=valid & mask, other=0.0)
    y = tl.sigmoid(xval)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, pad_width: tuple):
        super(ModelNew, self).__init__()
        self.pad_l = int(pad_width[0])
        self.pad_r = int(pad_width[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        C, W = x.shape
        Wout = W + self.pad_l + self.pad_r
        out = torch.empty((C, Wout), dtype=x.dtype, device=x.device)
        BLOCK = 256
        total = C * Wout
        grid = (triton.cdiv(total, BLOCK),)
        _pad1d_sigmoid_kernel[grid](
            x, out, C, W, Wout, self.pad_l, self.pad_r,
            BLOCK=BLOCK,
        )
        return [out]
