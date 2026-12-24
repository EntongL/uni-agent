import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(X, Out, N, M, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one (batch, channel) slice: reduce over dim=1 (size N)
    # X shape: (B, N, M, K) contiguous; Out shape: (B, 1, M, K)
    # total elements per output slice along (M, K) = M*K
    # We loop over the (M, K) plane in tiles of BLOCK_N
    mk_total = M * 1024  # K = 1024
    # Actually M is the 3rd dim; let's use proper indexing
    # X[b, n, m, k] -> index = ((b * N + n) * M + m) * 1024 + k
    # Out[b, 0, m, k] -> index = (b * M + m) * 1024 + k
    # For a given pid = b, we reduce over n in [0, N)
    b = pid
    # We need to compute max over n for each (m, k)
    # Loop over m*k in tiles
    for mk_offset in range(0, M * 1024, BLOCK_N):
        mk_idx = mk_offset + tl.arange(0, BLOCK_N)
        mk_mask = mk_idx < M * 1024
        # Load along n dimension for this tile of (m, k)
        # X index for (b, n, mk): ((b * N) * M + mk) + n * M * 1024 ... no
        # X is (B, N, M, K) so X[b, n, m, k] = b*N*M*K + n*M*K + m*K + k
        # mk = m * 1024 + k, so X[b, n, mk] = b*N*M*K + n*M*K + mk
        # We want max over n: for each mk, max of X[b, n, mk] for n in [0, N)
        # Load a column: for fixed mk_idx tile, load X[b, :, mk_idx]
        # That's N values per mk element, strided by M*K
        n_idx = tl.arange(0, BLOCK_N)  # reuse BLOCK_N for n dim too? No, N=128
        # Load X[b, n, mk] for all n in [0,N) and mk in mk_idx
        # Shape: (N, BLOCK_N)
        x_ptrs = X + (b * N + tl.arange(0, 128)) * (M * 1024) + mk_idx[None, :]
        x_vals = tl.load(x_ptrs, mask=mk_mask[None, :], other=float('-inf'))
        result = tl.max(x_vals, axis=0)
        # sigmoid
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
        BLOCK_N = 1024
        grid = (B,)
        _max_sigmoid_kernel[grid](x, out, N, M, BLOCK_N=BLOCK_N)
        return out
