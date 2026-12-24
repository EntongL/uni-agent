import torch
import triton
import triton.language as tl


@triton.jit
def _unfold_kernel(
    x_ptr, out_ptr,
    C, H, W,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # Each program handles one output spatial position (oh, ow) for all
    # channels and all batch elements.
    oh = tl.program_id(0)
    ow = tl.program_id(1)

    # Output layout: [batch, C*3*3, H*W]
    # For a given (oh, ow), the 3x3 window in the padded input is:
    #   for dy in [-1, 0, 1], dx in [-1, 0, 1]:
    #       ih = oh + dy, iw = ow + dx
    #       value = x[b, c, ih, iw] if 0<=ih<H and 0<=iw<W else 0
    # Output index for channel c, position (dy,dx):
    #   out[b, c*9 + (dy+1)*3 + (dx+1), oh*W + ow]

    for b in range(0, tl.num_programs(2)):
        for c in range(C):
            for dy in tl.static_range(-1, 2):
                for dx in tl.static_range(-1, 2):
                    ih = oh + dy
                    iw = ow + dx
                    valid = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
                    val = tl.load(x_ptr + ((b * C + c) * H + ih) * W + iw,
                                  mask=valid, other=0.0)
                    out_idx = ((b * (C * 9) + c * 9 + (dy + 1) * 3 + (dx + 1)) * H + oh) * W + ow
                    tl.store(out_ptr + out_idx, val)


def _unfold(x):
    x = x.contiguous()
    B, C, H, W = x.shape
    out = torch.empty((B, C * 9, H * W), dtype=x.dtype, device=x.device)
    grid = (H, W, B)
    _unfold_kernel[grid](x, out, C, H, W, BLOCK_H=1, BLOCK_W=1)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        return _unfold(x)
