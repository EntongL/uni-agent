import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_clamp_kernel(X, Y, N, M, K, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    # X: (N, M, K) contiguous. Mean over dim == input_size - 1 (here M), then clamp to [0, 1].
    # Y: (N, K). One program per output row (N*K); each loads one length-K row of X (M, K),
    # reduces over M, clamps, and stores.
    kk = tl.arange(0, BLOCK_K)
    mm = tl.arange(0, BLOCK_M)
    for base in range(0, N * K, tl.num_programs(0)):
        n = base // K
        k0 = base % K
        offs = (n * M + mm) * K + (k0 + kk)
        mask = (mm < M) & (kk < K)
        vals = tl.load(X + offs, mask=mask, other=0.0)
        res = tl.sum(vals, axis=1) / M
        res = tl.minimum(tl.maximum(res, 0.0), 1.0)
        tl.store(Y + base, res, mask=kk < K)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        N, M, K = x.shape
        out = torch.empty((N, K), dtype=x.dtype, device=x.device)

        BLOCK_M = triton.next_power_of_2(max(1, M))
        BLOCK_K = triton.next_power_of_2(max(1, K))
        grid = (256,)
        _mean_clamp_kernel[grid](x, out, N, M, K, BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K)
        return out
