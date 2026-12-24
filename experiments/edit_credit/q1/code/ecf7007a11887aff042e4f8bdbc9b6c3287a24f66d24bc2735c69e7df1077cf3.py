import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    X, OUT,
    height, width,
    shift_amount,
    kh: tl.constexpr, kw: tl.constexpr,
    C: tl.constexpr,
):
    # Grid: (batch * oh * ow, )
    # Output shape: (batch, C*kh*kw, (H-kh+1)*(W-kw+1))
    # out[batch, (c*kh+ki)*kw+kj, oh*(W-kw+1)+ow] = x[batch, c, (oh+ki-shift)%H, (ow+kj-shift)%W]
    # torch.roll(x, shift, dims) means rolled[h] = x[(h - shift) % H]

    pid = tl.program_id(0)
    out_w = width - kw + 1
    ohw_count = (height - kh + 1) * out_w
    ohw = pid % ohw_count
    batch = pid // ohw_count
    oh = ohw // out_w
    ow = ohw % out_w

    for c in tl.static_range(C):
        for ki in tl.static_range(kh):
            for kj in tl.static_range(kw):
                # Ensure positive before modulo (Triton % is C-style truncating)
                src_h = (oh + ki - shift_amount + height) % height
                src_w = (ow + kj - shift_amount + width) % width
                val = tl.load(X + (batch * C + c) * height * width + src_h * width + src_w)
                out_idx = (batch * C * kh * kw + (c * kh + ki) * kw + kj) * ohw_count + ohw
                tl.store(OUT + out_idx, val)


class ModelNew(nn.Module):
    def __init__(self, shift_amount, batch_size, input_channels, kernel_size, height, width):
        super().__init__()
        self.shift_amount = shift_amount
        self.batch_size = batch_size
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.height = height
        self.width = width
        self.kh = kernel_size[0] if isinstance(kernel_size, (tuple, list)) else kernel_size
        self.kw = kernel_size[1] if isinstance(kernel_size, (tuple, list)) else kernel_size

    def forward(self, x):
        batch_size = x.shape[0]
        C = x.shape[1]
        H = x.shape[2]
        W = x.shape[3]
        kh = self.kh
        kw = self.kw
        shift = self.shift_amount

        out_h = H - kh + 1
        out_w = W - kw + 1
        ohw_count = out_h * out_w

        out = torch.empty((batch_size, C * kh * kw, ohw_count), dtype=x.dtype, device=x.device)

        grid = (batch_size * ohw_count,)

        _roll_unfold_kernel[grid](
            x, out,
            H, W,
            shift,
            kh=kh, kw=kw,
            C=C,
        )
        return out
