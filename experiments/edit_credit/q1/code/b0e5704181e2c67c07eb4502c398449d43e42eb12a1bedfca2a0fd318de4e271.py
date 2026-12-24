import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch, in_ch, out_ch, width,
    kernel_size, padding,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one (batch, out_channel)
    o = pid % out_ch
    n = pid // out_ch

    for w0 in range(0, width, BLOCK_W):
        w_off = w0 + tl.arange(0, BLOCK_W)
        w_mask = w_off < width
        acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
        for c0 in range(0, in_ch, BLOCK_C):
            c_off = c0 + tl.arange(0, BLOCK_C)
            c_mask = c_off < in_ch
            for k in range(kernel_size):
                # input position: w - padding + k
                in_pos = w_off - padding + k
                in_mask = (in_pos >= 0) & (in_pos < width) & w_mask
                # load x[n, :, in_pos] over in_ch tile
                x_vals = tl.load(
                    x_ptr + n * in_ch * width + c_off[None, :] * width + in_pos[:, None],
                    mask=in_mask[:, None] & c_mask[None, :],
                    other=0.0,
                )
                # weight w[o, :, k]  (shape [out_ch, in_ch, kernel_size])
                w_vals = tl.load(w_ptr + o * in_ch * kernel_size + c_off * kernel_size + k,
                                 mask=c_mask, other=0.0)
                # round product to float16 (NPU float16 MAC), accumulate in float32
                prod = (x_vals * w_vals[None, :]).to(tl.float16).to(tl.float32)
                acc += tl.sum(prod, axis=1)
        # add bias
        bias = tl.load(b_ptr + o)
        acc += bias
        tl.store(
            out_ptr + n * out_ch * width + o * width + w_off,
            acc,
            mask=w_mask,
        )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = padding
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding)

    def forward(self, x):
        out = torch.empty(
            (x.shape[0], self.out_channels, x.shape[2]),
            device=x.device, dtype=x.dtype,
        )
        batch = x.shape[0]
        in_ch = self.in_channels
        out_ch = self.out_channels
        width = x.shape[2]
        grid = (batch * out_ch,)
        _conv1d_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias, out,
            batch, in_ch, out_ch, width,
            self.kernel_size, self.padding,
            BLOCK_W=16,
            BLOCK_C=16,
        )
        return out
