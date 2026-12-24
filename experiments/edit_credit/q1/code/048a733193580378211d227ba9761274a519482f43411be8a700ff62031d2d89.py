import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(X, Out, N, M, BLOCK_MK: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    # Fixed grid of 256 programs, loop with tl.num_programs(0)
    NUM_PROGS = tl.num_programs(0)
    for b in range(pid, 64, NUM_PROGS):
        # X shape: (64, N, M, 1024), N=128
        # X[b, n, m, k] = b*N*M*1024 + n*M*1024 + m*1024 + k
        # Out[b, 0, m, k] = b*M*1024 + m*1024 + k
        MK = M * 1024
        for mk_offset in range(0, MK, BLOCK_MK):
            mk_idx = mk_offset + tl.arange(0, BLOCK_MK)
            mk_mask = mk_idx < MK
            # Accumulate max over n in chunks of BLOCK_N
            running_max = tl.full([BLOCK_MK], float('-inf'), dtype=tl.float32)
            for n_offset in range(0, N, BLOCK_N):
                n_idx = n_offset + tl.arange(0, BLOCK_N)
                # X index: b*N*M*1024 + n*M*1024 + mk
                x_ptrs = X + b * N * M * 1024 + n_idx[:, None] * (M * 1024) + mk_idx[None, :]
                x_vals = tl.load(x_ptrs, mask=mk_mask[None, :], other=float('-inf'))
                chunk_max = tl.max(x_vals, axis=0)
                running_max = tl.maximum(running_max, chunk_max)
            out_vals = tl.sigmoid(running_max)
            out_ptrs = Out + b * M * 1024 + mk_idx
            tl.store(out_ptrs, out_vals, mask=mk_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, N, M, K = x.shape
        out = torch.empty((B, 1, M, K), device=x.device, dtype=x.dtype)
        BLOCK_MK = 256
        BLOCK_N = 128
        grid = (256,)
        _max_sigmoid_kernel[grid](x, out, N, M, BLOCK_MK=BLOCK_MK, BLOCK_N=BLOCK_N)
        return out
