import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad_kernel(
    x_ptr,
    out_ptr,
    in_n, in_c, in_h, in_w,
    out_c, out_h, out_w,
    total,
    pad,
    BLOCK: tl.constexpr,
):
    # F.pad(x, (p,p,p,p)) pads the last two dims: prepends p and appends p
    # along H, and prepends p and appends p along C. Output shape is
    # (in_n, in_c + 2p, in_h + 2p, in_w). out[n,c,h,w] = relu(x[n,c-p,h-p,w])
    # when the input coord is in range, else 0.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    out_w = out_w
    out_h_stride = out_w
    out_c_stride = out_h * out_w
    out_n_stride = out_c * out_h * out_w

    in_w = in_w
    in_h_stride = in_w
    in_c_stride = in_h * in_w
    in_n_stride = in_c * in_h * in_w

    for start in range(pid * BLOCK, total, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total

        o_w = offs % out_w
        tmp = offs // out_w
        o_h = tmp % out_h
        tmp = tmp // out_h
        o_c = tmp % out_c
        o_n = tmp // out_c

        i_c = o_c - pad
        i_h = o_h - pad
        i_w = o_w

        valid = (
            mask
            & (i_c >= 0) & (i_c < in_c)
            & (i_h >= 0) & (i_h < in_h)
            & (i_w >= 0) & (i_w < in_w)
        )

        in_idx = (
            o_n * in_n_stride
            + i_c * in_c_stride
            + i_h * in_h_stride
            + i_w
        )
        in_idx = tl.where(valid, in_idx, 0)

        val = tl.load(x_ptr + in_idx, mask=valid, other=0.0)
        val = tl.maximum(val, 0.0)

        tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, padding_size):
        super().__init__()
        self.relu = nn.ReLU()
        self.padding_size = padding_size

    def forward(self, x):
        pad = self.padding_size
        in_n, in_c, in_h, in_w = x.shape
        out_c = in_c + 2 * pad
        out_h = in_h + 2 * pad
        out_w = in_w
        total = in_n * out_c * out_h * out_w
        out = torch.empty((in_n, out_c, out_h, out_w), dtype=x.dtype, device=x.device)

        BLOCK = 1024
        grid = (256,)
        _relu_pad_kernel[grid](
            x,
            out,
            in_n, in_c, in_h, in_w,
            out_c, out_h, out_w,
            total,
            pad,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
