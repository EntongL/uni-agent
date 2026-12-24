import torch
import triton
import triton.language as tl


@triton.jit
def _unfold_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    BLOCK: tl.constexpr,
):
    # Grid: (H, W, 1). Each program handles one output spatial position (oh, ow)
    # and loops over all batch elements.
    oh = tl.program_id(0)
    ow = tl.program_id(1)

    for b in range(B):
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
    grid = (H, W, 1)
    _unfold_kernel[grid](x, out, B, C, H, W, BLOCK=1)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        return _unfold(x)
