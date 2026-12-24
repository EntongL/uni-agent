import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(X, Out, M, BLOCK_MK: tl.constexpr, BLOCK_N: tl.constexpr):
    b = tl.program_id(0)
    # X shape: (B, N, M, K) where N=128, K=1024
    # X[b, n, m, k] = b*N*M*K + n*M*K + m*K + k
    # Out[b, 0, m, k] = b*M*K + m*K + k
    # For each (m, k), compute max over n in [0, N), then sigmoid
    # Loop over m*k plane in tiles of BLOCK_MK
    MK = M * 1024
    for mk_offset in range(0, MK, BLOCK_MK):
        mk_idx = mk_offset + tl.arange(0, BLOCK_MK)
        mk_mask = mk_idx < MK
        # Load X[b, n, mk] for n in [0, BLOCK_N), mk in mk_idx
        # X index: b*N*M*K + n*M*K + mk
        # Shape: (BLOCK_N, BLOCK_MK)
        n_idx = tl.arange(0, BLOCK_N)
        x_ptrs = X + b * 128 * M * 1024 + n_idx[:, None] * (M * 1024) + mk_idx[None, :]
        x_vals = tl.load(x_ptrs, mask=mk_mask[None, :], other=float('-inf'))
        result = tl.max(x_vals, axis=0)
        out_vals = tl.sigmoid(result)
        out_ptrs = Out + b * M * 1024 + mk_idx
        tl.store(out_ptrs, out_vals, mask=mk_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, N, M, K = x.shape
        out = torch.empty((B, 1, M, K), device=x.device, dtype=x.dtype)
        BLOCK_MK = 1024
        BLOCK_N = 128
        grid = (B,)
        _max_sigmoid_kernel[grid](x, out, M, BLOCK_MK=BLOCK_MK, BLOCK_N=BLOCK_N)
        return out
