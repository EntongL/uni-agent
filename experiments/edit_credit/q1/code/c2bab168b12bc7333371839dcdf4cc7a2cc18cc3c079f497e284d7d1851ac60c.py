import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(X, Out, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    # X shape: (64, 128, 512, 1024)
    # Output shape: (64, 1, 512, 1024)
    # output[b, 0, c, d] = sigmoid(max over n in [0,128) of x[b, n, c, d])
    #
    # Each program handles a range of (b, c) pairs.
    # For each (b,c) pair, we process d in chunks of BLOCK_D.
    # For each chunk, load (BLOCK_N, BLOCK_D) tile and reduce along axis 0.

    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)

    # Total (b, c) pairs = 64 * 512 = 32768
    pairs_per_prog = 32768 // num_progs  # 128

    for i in range(pairs_per_prog):
        pair_idx = pid * pairs_per_prog + i
        b = pair_idx // 512
        c = pair_idx % 512

        # Process d dimension in chunks of BLOCK_D
        for d_start in range(0, 1024, BLOCK_D):
            n_offsets = tl.arange(0, BLOCK_N)  # 128
            d_offsets = d_start + tl.arange(0, BLOCK_D)
            # Load tile: (BLOCK_N, BLOCK_D)
            tile = tl.load(X + (b * 128 * 512 * 1024) + n_offsets[:, None] * (512 * 1024) + c * 1024 + d_offsets[None, :])
            # Reduce along axis 0 (the n dimension)
            result = tl.max(tile, axis=0)  # shape (BLOCK_D,)
            # Apply sigmoid
            result = tl.sigmoid(result)
            # Store to output: out[b, 0, c, d_start:d_start+BLOCK_D]
            tl.store(Out + b * 512 * 1024 + c * 1024 + d_offsets, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty((64, 1, 512, 1024), device=x.device, dtype=x.dtype)
        _max_sigmoid_kernel[(256,)](x, out, BLOCK_N=128, BLOCK_D=256)
        return out
