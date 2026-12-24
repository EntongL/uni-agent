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
    # Total (b, c) pairs = 64 * 512 = 32768
    # Each program handles pairs_per_prog (b,c) pairs.
    # For each pair, process d in chunks of BLOCK_D (1024/BLOCK_D chunks).
    # For each chunk, loop over n in chunks of BLOCK_N (128/BLOCK_N iterations).

    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)

    pairs_per_prog = 32768 // num_progs  # 128

    for i in range(pairs_per_prog):
        pair_idx = pid * pairs_per_prog + i
        b = pair_idx // 512
        c = pair_idx % 512

        for d_start in range(0, 1024, BLOCK_D):
            d_offsets = d_start + tl.arange(0, BLOCK_D)

            # Initialize max to negative infinity
            result = tl.full([BLOCK_D], float('-inf'), dtype=tl.float32)

            # Loop over n in chunks of BLOCK_N
            for n_start in range(0, 128, BLOCK_N):
                n_offsets = n_start + tl.arange(0, BLOCK_N)
                # Load (BLOCK_N, BLOCK_D) tile from X
                # X[b, n, c, d] is at offset b*128*512*1024 + n*512*1024 + c*1024 + d
                tile = tl.load(X + (b * 128 * 512 * 1024) + n_offsets[:, None] * (512 * 1024) + c * 1024 + d_offsets[None, :])
                tile_max = tl.max(tile, axis=0)
                result = tl.maximum(result, tile_max)

            # Apply sigmoid
            result = tl.sigmoid(result)
            # Store to Out[b, 0, c, d_start:d_start+BLOCK_D]
            # Out linear index: b*512*1024 + c*1024 + d
            tl.store(Out + b * 512 * 1024 + c * 1024 + d_offsets, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty((64, 1, 512, 1024), device=x.device, dtype=x.dtype)
        _max_sigmoid_kernel[(256,)](x, out, BLOCK_N=32, BLOCK_D=64)
        return out
