import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out,
                        N, K,
                        BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr):
    # Each program handles a tile of K rows. For each row k (contiguous
    # length-N segment) compute the cumulative sum along dim 1 (the N axis)
    # then apply mish = x * sigmoid(x).
    nprog = tl.num_programs(0)
    pid = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    for k0 in range(pid * BLOCK_K, K, nprog * BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        tile = tl.load(X + offs_k[:, None] * N + offs_n[None, :],
                       mask=mask_k[:, None] & mask_n[None, :],
                       other=0.0).to(tl.float32)
        cum = tl.cumsum(tile, axis=1)
        out = cum * tl.sigmoid(cum)
        tl.store(Out + offs_k[:, None] * N + offs_n[None, :],
                 out.to(Out.dtype.element_ty),
                 mask=mask_k[:, None] & mask_n[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[1]
        K = x.numel() // N
        _cumsum_mish_kernel[(256,)](x, out, N, K, BLOCK_K=32, BLOCK_N=64)
        return out
