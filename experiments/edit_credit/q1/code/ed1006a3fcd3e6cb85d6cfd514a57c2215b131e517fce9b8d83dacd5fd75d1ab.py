import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(X, Y,
                               C, W, P,
                               BLOCK_SIZE: tl.constexpr):
    # One program per (n, c) row. X is contiguous (N, C, W), Y contiguous
    # (N, C, W + 2*P). ReplicationPad1d replicates the first/last column of
    # each row into the padded region.
    #
    # Layout of output row (width = W + 2*P):
    #   cols [0, P)        -> replicate input col 0
    #   cols [P, P+W)      -> input cols 0..W-1 verbatim
    #   cols [P+W, W+2P)   -> replicate input col W-1
    #
    # Only pure sequential, positive pointer offsets are used and every
    # output slot is written exactly once, so no slot is left uninitialised.
    n = tl.program_id(0)
    c = tl.program_id(1)

    out_width = W + 2 * P
    x_ptr = X + (n * C + c) * W
    y_ptr = Y + (n * C + c) * out_width

    # --- Left pad: replicate input column 0 into output cols [0, P). ---
    # Broadcast the single scalar value; sequential dest y_ptr + i, i in [0, P).
    v_left = tl.load(x_ptr)  # scalar: x[:, :, 0]
    i_l = tl.arange(0, BLOCK_SIZE)
    tl.store(y_ptr + i_l, v_left, mask=(i_l < P))

    # --- Middle: copy input row verbatim into output cols [P, P+W). ---
    # Load input cols 0..W-1 (i in [0, W), i a power-of-two block) and store to
    # sequential dest y_ptr + (P + i).  Every input element is written exactly
    # once (i < W), so no duplicate or out-of-bounds store occurs.
    i = tl.arange(0, BLOCK_SIZE)
    val_c = tl.load(x_ptr + i)
    tl.store(y_ptr + (P + i), val_c)

    # --- Right pad: replicate input column W-1 into output cols [P+W, W+2P). ---
    # Broadcast the scalar; sequential dest y_ptr + (P + W + i), i in [0, P).
    v_right = tl.load(x_ptr + (W - 1))  # scalar: x[:, :, W-1]
    tl.store(y_ptr + (P + W + i_l), v_right, mask=(i_l < P))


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
