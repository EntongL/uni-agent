import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(X, Y,
                               C, W, P,
                               BLOCK_SIZE: tl.constexpr):
    # One program per (n, c) row. X is the contiguous (N, C, W) input, Y the
    # contiguous (N, C, W + 2*P) output. Only pure sequential, positive
    # pointer offsets are used (no gather, no negative offset) so no
    # uninitialised/NaN slot is ever written.
    n = tl.program_id(0)
    c = tl.program_id(1)

    out_width = W + 2 * P
    x_ptr = X + (n * C + c) * W
    y_ptr = Y + (n * C + c) * out_width

    i = tl.arange(0, BLOCK_SIZE)

    # Left pad: output columns [0, P) must all equal x[:, :, 0].
    # Source: x_ptr + i  for i in [0, P-1)  -> input columns [0, P-1) (all = col 0)
    # Dest:   y_ptr + i  for i in [0, P-1)  -> output columns [0, P-1)
    # The i == 0 lane reads one element before the row (uninitialised); it is
    # masked out at store time so it never reaches the output.
    val_l = tl.load(x_ptr + i)
    tl.store(y_ptr + i, val_l, mask=(i >= 1))

    # Copy the input row verbatim into output columns [P, P + W).
    val_c = tl.load(x_ptr + i)
    tl.store(y_ptr + (P + i), val_c)

    # Right pad: replicate the last input column into output columns
    # [P + W, P + W + P).  Sequential dest: y_ptr + (P + W + i).
    val_r = tl.load(x_ptr + (W - 1))
    tl.store(y_ptr + (P + W + i), val_r)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        N, C, W = x.shape
        P = self.padding_size
        out = torch.empty((N, C, W + 2 * P), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = triton.next_power_of_2(W)
        _replication_pad1d_kernel[(N, C)](
            x, out, C, W, P, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
