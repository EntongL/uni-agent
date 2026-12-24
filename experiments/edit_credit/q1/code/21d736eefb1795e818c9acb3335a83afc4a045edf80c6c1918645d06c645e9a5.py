import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad_kernel(
    x_ptr,
    out_ptr,
    n_in,
    in_channels,
    height,
    width,
    padding_size,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for base in range(pid, n_in, nprog):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < n_in
        flat = tl.where(mask, idx, 0)

        batch = flat // (in_channels * height * width)
        rem = flat % (in_channels * height * width)
        c = rem // (height * width)
        rem2 = rem % (height * width)
        h = rem2 // width
        w = rem2 % width

        val = tl.load(x_ptr + flat, mask=mask, other=0.0)
        val = tl.maximum(val, 0.0)

        # F.pad with 4 equal args pads the last two dims (height, width) only.
        ob = batch
        oc = c
        oh = h + padding_size
        ow = w + padding_size

        # Strides use the ORIGINAL height/width (per-channel = height*width,
        # per-row = width); the padding is folded into the oh/ow offsets.
        out_flat = (((ob * in_channels + oc) * height + oh) * width + ow)
        tl.store(out_ptr + out_flat, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, padding_size):
        super().__init__()
        self.padding_size = padding_size
        self.in_features = in_features

    def forward(self, x):
        batch_size = x.shape[0]
        in_channels = x.shape[1]
        height = x.shape[2]
        width = x.shape[3]
        p = self.padding_size

        out_channels = in_channels
        out_height = height + 2 * p
        out_width = width + 2 * p

        out = torch.zeros(
            (batch_size, out_channels, out_height, out_width),
            dtype=x.dtype,
            device=x.device,
        )

        n_in = x.numel()
        BLOCK = 1024
        grid = (256,)
        _relu_pad_kernel[grid](
            x,
            out,
            n_in,
            in_channels,
            height,
            width,
            p,
            BLOCK=BLOCK,
        )
        return out
