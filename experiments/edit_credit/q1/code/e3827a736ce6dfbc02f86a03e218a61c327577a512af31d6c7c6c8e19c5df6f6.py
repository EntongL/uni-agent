import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad_kernel(
    x_ptr,
    out_ptr,
    in_n, in_c, in_h, in_w,
    out_n, out_c, out_h, out_w,
    pad,
    BLOCK: tl.constexpr,
):
    # Linear index over output tensor.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    total = out_n * out_c * out_h * out_w
    out_h_stride = out_w
    out_c_stride = out_h * out_w
    out_n_stride = out_c * out_h * out_w

    # Strides for input (unpadded) tensor.
    in_h_stride = in_w
    in_c_stride = in_h * in_w
    in_n_stride = in_c * in_h * in_w

    for start in range(pid * BLOCK, total, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total

        # Decompose linear output index.
        o_w = offs % out_w
        tmp = offs // out_w
        o_h = tmp % out_h
        tmp = tmp // out_h
        o_c = tmp % out_c
        o_n = tmp // out_c

        # Map to input coords by removing padding.
        i_n = o_n
        i_c = o_c - pad
        i_h = o_h - pad
        i_w = o_w - pad

        valid = (
            mask
            & (i_c >= 0) & (i_c < in_c)
            & (i_h >= 0) & (i_h < in_h)
            & (i_w >= 0) & (i_w < in_w)
        )

        in_idx = i_n * in_n_stride + i_c * in_c_stride + i_h * in_h_stride + i_w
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
        out_n, out_c, out_h, out_w = (
            in_n,
            in_c + 2 * pad,
            in_h + 2 * pad,
            in_w + 2 * pad,
        )
        out = torch.empty((out_n, out_c, out_h, out_w), dtype=x.dtype, device=x.device)

        total = out_n * out_c * out_h * out_w
        BLOCK = 1024
        grid = (256,)
        _relu_pad_kernel[grid](
            x,
            out,
            in_n, in_c, in_h, in_w,
            out_n, out_c, out_h, out_w,
            pad,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
