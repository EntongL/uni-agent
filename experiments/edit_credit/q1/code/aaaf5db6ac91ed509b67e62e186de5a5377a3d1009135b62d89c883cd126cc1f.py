import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad_kernel(
    x_ptr,
    out_ptr,
    total,
    B,
    C,
    H,
    W,
    pad,
    OUT_H,
    OUT_W,
    sxb,
    sxc,
    syb,
    syc,
):
    pid = tl.program_id(0)
    for base in range(pid, total, tl.num_programs(0)):
        ow = base % OUT_W
        tmp = base // OUT_W
        oh = tmp % OUT_H
        tmp = tmp // OUT_H
        c = tmp % C
        b = tmp // C

        ih = oh - pad
        iw = ow - pad
        valid = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

        in_off = b * sxb + c * sxc + ih * W + iw
        x = tl.load(x_ptr + in_off, mask=valid, other=0.0)
        y = tl.maximum(x, 0.0)
        out_off = b * syb + c * syc + oh * OUT_W + ow
        tl.store(out_ptr + out_off, y, mask=valid)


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
        total = B * C * OUT_H * OUT_W
        grid = (256,)
        _relu_pad_kernel[grid](
            x,
            out,
            total,
            B,
            C,
            H,
            W,
            pad,
            OUT_H,
            OUT_W,
            C * H * W,
            H * W,
            C * OUT_H * OUT_W,
            OUT_H * OUT_W,
            num_warps=4,
        )
        return out
