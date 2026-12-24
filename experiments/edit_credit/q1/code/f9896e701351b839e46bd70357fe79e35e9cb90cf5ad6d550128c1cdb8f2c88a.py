import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    X, OUT,
    batch_size, height, width,
    shift_amount,
    kh: tl.constexpr, kw: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Each program handles one (batch, kh, kw) output column-block
    # Output shape: (batch, C*kh*kw, (H-kh+1)*(W-kw+1))
    # For each output position (oh, ow), value = rolled_x[c, oh+ki, ow+kj]
    # rolled_x[c, h, w] = x[c, (h - shift) % H, (w - shift) % W]

    pid = tl.program_id(0)
    kh_kj = kh * kw
    # pid encodes (batch, oh, ow)
    # total outputs per channel-patch: (H-kh+1)*(W-kw+1)
    ohw = pid % ((height - kh + 1) * (width - kw + 1))
    batch = pid // ((height - kh + 1) * (width - kw + 1))

    oh = ohw // (width - kw + 1)
    ow = ohw % (width - kw + 1)

    for c in range(0, BLOCK_C):
        for ki in tl.static_range(kh):
            for kj in tl.static_range(kw):
                src_h = (oh + ki - shift_amount) % height
                src_w = (ow + kj - shift_amount) % width
                val = tl.load(X + batch * height * width + c * height * width + src_h * width + src_w)
                # output index: ((c * kh + ki) * kw + kj) * (ohw_count) + ohw
                out_idx = ((c * kh + ki) * kw + kj) * ((height - kh + 1) * (width - kw + 1)) + ohw
                tl.store(OUT + out_idx, val)


@triton.jit
def _roll_unfold_kernel_2d(
    X, OUT,
    height, width,
    shift_amount,
    kh: tl.constexpr, kw: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Grid: (batch * oh * ow, )
    # Each program loads a (BLOCK_C, kh, kw) tile and writes to output
    # Output shape: (batch, C*kh*kw, (H-kh+1)*(W-kw+1))
    # out[batch, (c*kh+ki)*kw+kj, oh*(W-kw+1)+ow] = x[batch, c, (oh+ki-shift)%H, (ow+kj-shift)%W]

    pid = tl.program_id(0)
    ohw_count = (height - kh + 1) * (width - kw + 1)
    ohw = pid % ohw_count
    batch = pid // ohw_count
    oh = ohw // (width - kw + 1)
    ow = ohw % (width - kw + 1)

    # Load a (BLOCK_C, kh, kw) tile from rolled input
    for c in range(0, BLOCK_C):
        for ki in tl.static_range(kh):
            for kj in tl.static_range(kw):
                src_h = (oh + ki - shift_amount) % height
                src_w = (ow + kj - shift_amount) % width
                val = tl.load(X + (batch * BLOCK_C + c) * height * width + src_h * width + src_w)
                out_idx = (batch * BLOCK_C * kh * kw + (c * kh + ki) * kw + kj) * ohw_count + ohw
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

        # Grid: one program per (batch, oh, ow)
        grid = (batch_size * ohw_count,)

        _roll_unfold_kernel_2d[grid](
            x, out,
            H, W,
            shift,
            kh=kh, kw=kw,
            BLOCK_C=C,
        )
        return out
