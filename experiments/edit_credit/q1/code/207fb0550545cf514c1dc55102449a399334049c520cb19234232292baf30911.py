import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(X, Out, BLOCK_N: tl.constexpr, BLOCK_OUT: tl.constexpr):
    # X shape: (64, 128, 512, 1024)
    # Output shape: (64, 1, 512, 1024)
    # output[b, 0, c, d] = sigmoid(max over n in [0,128) of x[b, n, c, d])
    #
    # We linearize the output as (64 * 512 * 1024) elements.
    # Each program handles a chunk of output elements.
    # For each output element, we need to reduce over dim=1 (size 128).
    #
    # Strategy: each program handles BLOCK_OUT output elements at a time.
    # For each output element (b, c, d), we load x[b, :, c, d] (128 values) and take max.
    #
    # To make this efficient, we process output elements in blocks.
    # Output linear index: idx = b * 512 * 1024 + c * 1024 + d
    # For a given output block, we need x[b, n, c, d] for n in [0, 128)
    #
    # Let's process one (b, c) row at a time: 1024 output elements per (b, c) pair.
    # Total (b, c) pairs = 64 * 512 = 32768
    # With 256 programs, each handles 32768/256 = 128 (b,c) pairs.
    # For each (b,c) pair, we load a (128, 1024) tile from X and reduce along dim 0.

    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)

    # Each program handles a range of (b, c) pairs
    # Total pairs = 64 * 512 = 32768
    pairs_per_prog = 32768 // num_progs  # 128

    for i in range(pairs_per_prog):
        pair_idx = pid * pairs_per_prog + i
        b = pair_idx // 512
        c = pair_idx % 512

        # Load x[b, :, c, :] -> shape (128, 1024)
        # X is (64, 128, 512, 1024), so x[b, n, c, d] is at offset b*128*512*1024 + n*512*1024 + c*1024 + d
        n_offsets = tl.arange(0, BLOCK_N)  # 128
        d_offsets = tl.arange(0, BLOCK_OUT)  # 1024
        # Load tile: (BLOCK_N, BLOCK_OUT)
        tile = tl.load(X + (b * 128 * 512 * 1024) + n_offsets[:, None] * (512 * 1024) + c * 1024 + d_offsets[None, :])
        # Reduce along axis 0 (the n dimension)
        result = tl.max(tile, axis=0)  # shape (BLOCK_OUT,)
        # Apply sigmoid
        result = tl.sigmoid(result)
        # Store to output: out[b, 0, c, :]
        tl.store(Out + b * 512 * 1024 + c * 1024 + d_offsets, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x shape: (64, 128, 512, 1024)
        # output shape: (64, 1, 512, 1024)
        out = torch.empty((64, 1, 512, 1024), device=x.device, dtype=x.dtype)
        _max_sigmoid_kernel[(256,)](x, out, BLOCK_N=128, BLOCK_OUT=1024)
        return out
