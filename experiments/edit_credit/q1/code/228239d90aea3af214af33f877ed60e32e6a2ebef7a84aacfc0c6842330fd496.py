import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(x_ptr, out_ptr,
                              B, C, W, P,
                              BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C
    start = tl.program_id(1)
    offs = start + tl.arange(0, BLOCK_SIZE)
    mask = offs < (W + 2 * P)

    # source index in original width, clamped to [0, W-1]
    src = offs - P
    src = tl.maximum(0, tl.minimum(W - 1, src))

    in_ptr = x_ptr + (b * C + c) * W + src
    out_ptr_i = out_ptr + (b * C + c) * (W + 2 * P) + offs

    vals = tl.load(in_ptr, mask=mask)
    tl.store(out_ptr_i, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        B, C, W = x.shape
        P = self.padding_size
        out = torch.empty((B, C, W + 2 * P), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 256
        grid = (B * C, triton.cdiv(W + 2 * P, BLOCK_SIZE))
        _replication_pad1d_kernel[grid](x, out, B, C, W, P, BLOCK_SIZE=BLOCK_SIZE)
        return out
