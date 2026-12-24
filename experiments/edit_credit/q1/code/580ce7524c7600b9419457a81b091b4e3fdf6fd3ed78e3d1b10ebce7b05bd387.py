import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool_and_stack_kernel(
    x_ptr, out_ptr,
    batch, channels, width, output_size,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    out_idx = pid % output_size
    bc = pid // output_size
    ch = bc % channels
    b = bc // channels

    start = out_idx * width // output_size
    end = (out_idx + 1) * width // output_size
    length = end - start

    base = x_ptr + (b * channels + ch) * width
    total = tl.zeros([BLOCK_W], dtype=x_ptr.dtype.element_ty)
    for off in range(0, length, BLOCK_W):
        idx = off + tl.arange(0, BLOCK_W)
        mask = idx < length
        vals = tl.load(base + start + idx, mask=mask, other=0.0)
        total += vals
    result = tl.sum(total) / length

    # out shape: (2, batch, channels, output_size)
    # out[0, b, ch, out_idx] = result
    # out[1, b, ch, out_idx] = result
    elem_idx = (b * channels + ch) * output_size + out_idx
    total_elems = batch * channels * output_size
    tl.store(out_ptr + elem_idx, result)
    tl.store(out_ptr + total_elems + elem_idx, result)


class ModelNew(nn.Module):
    def __init__(self, in_channels, output_size):
        super().__init__()
        self.in_channels = in_channels
        self.output_size = output_size

    def forward(self, x):
        batch, channels, width = x.shape
        output_size = self.output_size
        device = x.device
        dtype = x.dtype

        out = torch.empty((2, batch, channels, output_size), device=device, dtype=dtype)

        grid = (batch * channels * output_size,)
        _pool_and_stack_kernel[grid](
            x, out,
            batch, channels, width, output_size,
            BLOCK_W=32,
        )
        return out
