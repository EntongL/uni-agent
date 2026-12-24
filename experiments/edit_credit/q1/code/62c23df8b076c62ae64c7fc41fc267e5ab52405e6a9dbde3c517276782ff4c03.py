import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(
    x_ptr, out_ptr,
    out_width, pad, width,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < out_width

    # Replication pad along the last dim: clamp the output index into [0, width-1]
    # so the left/right edge values are replicated.
    src = tl.where(offs < pad, 0, tl.where(offs >= width, width - 1, offs))
    val = tl.load(x_ptr + src, mask=mask)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        pad = self.padding_size
        B, C, W = x.shape
        out_width = W + 2 * pad
        out = torch.empty((B, C, out_width), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(out_width, BLOCK_SIZE),)
        if torch.npu.is_available():
            stream = torch.npu.current_stream()
            with torch.npu.stream(stream):
                _replication_pad1d_kernel[grid](
                    x, out, out_width, pad, W,
                    BLOCK_SIZE=BLOCK_SIZE,
                )
        else:
            _replication_pad1d_kernel[grid](
                x, out, out_width, pad, W,
                BLOCK_SIZE=BLOCK_SIZE,
            )
        return out
