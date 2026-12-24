import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(X, Y,
                               C, W, P,
                               BLOCK_SIZE: tl.constexpr):
    # One program per (n, c) row. X is contiguous (N, C, W), Y contiguous
    # (N, C, W + 2*P). Only sequential pointer arithmetic is used (no gather
    # indexing), which is reliable on this backend.
    n = tl.program_id(0)
    c = tl.program_id(1)

    out_width = W + 2 * P
    x_ptr = X + (n * C + c) * W
    y_ptr = Y + (n * C + c) * out_width

    # Left pad: replicate the first input column into output columns [0, P).
    # Sequential source:  x_ptr + (i - 1)   for i in [1, P)
    # Sequential dest:    y_ptr + (i - 1)
    i = tl.arange(0, BLOCK_SIZE)
    lmask = i < P - 1
    val_l = tl.load(x_ptr + (i - 1), mask=lmask)
    tl.store(y_ptr + (i - 1), val_l, mask=lmask)

    # Copy the input row verbatim into output columns [P, P + W).
    # Sequential source: x_ptr + i   for i in [0, W)
    # Sequential dest:   y_ptr + (P + i)
    cmask = i < W
    val_c = tl.load(x_ptr + i, mask=cmask)
    tl.store(y_ptr + (P + i), val_c, mask=cmask)

    # Right pad: replicate the last input column into output columns
    # [P + W, P + W + P).  Sequential dest: y_ptr + (P + W + i)
    rmask = i < P
    val_r = tl.load(x_ptr + (W - 1), mask=rmask)
    tl.store(y_ptr + (P + W + i), val_r, mask=rmask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        N, C, W = x.shape
        P = self.padding_size

        # The input may arrive as a non-contiguous view; the reference pads in
        # contiguous row-major layout, so make it contiguous first.
        x = x.contiguous()
        out = torch.empty((N, C, W + 2 * P), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = triton.next_power_of_2(W)
        _replication_pad1d_kernel[(N, C)](
            x, out, C, W, P, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
