import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad_kernel(
    x_ptr,
    out_ptr,
    n,
    H,
    W,
    pad,
    OUT_H,
    OUT_W,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    for base in range(pid, n, tl.num_programs(0)):
        o_idx = base
        oh = o_idx // OUT_W
        ow = o_idx % OUT_W
        ih = oh - pad
        iw = ow - pad
        valid = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
        in_off = ih * W + iw
        x = tl.load(x_ptr + in_off, mask=valid, other=0.0)
        y = tl.maximum(x, 0.0)
        tl.store(out_ptr + o_idx, y, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, in_features, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        pad = self.padding_size
        B, C, H, W = x.shape
        OUT_H = H + 2 * pad
        OUT_W = W + 2 * pad
        out = torch.empty(
            (B, C, OUT_H, OUT_W), dtype=x.dtype, device=x.device
        )
        n = B * C * OUT_H * OUT_W
        grid = (256,)
        _relu_pad_kernel[grid](
            x,
            out,
            n,
            H,
            W,
            pad,
            OUT_H,
            OUT_W,
            BLOCK=256,
            num_warps=4,
        )
        return out
