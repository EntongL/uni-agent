import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(
    x_ptr, out_ptr,
    N, C, W, P,
    BLOCK_W: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)

    # output width = W + 2*P
    out_w = W + 2 * P
    offs = tl.arange(0, BLOCK_W)
    mask = offs < out_w

    # source index: clamp to [0, W-1]
    src = tl.minimum(tl.maximum(offs - P, 0), W - 1)

    # input layout: (N, C, W)
    val = tl.load(x_ptr + (n * C + c) * W + src, mask=mask, other=0.0)
    tl.store(out_ptr + (n * C + c) * out_w + offs, val, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        x = x.contiguous()
        N, C, W = x.shape
        P = self.padding_size
        out_w = W + 2 * P
        out = torch.empty((N, C, out_w), device=x.device, dtype=x.dtype)

        BLOCK_W = _next_pow2(out_w)
        grid = (N, C)
        _replication_pad1d_kernel[grid](
            x, out, N, C, W, P,
            BLOCK_W=BLOCK_W,
        )
        return out
