import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out,
                        N, K,
                        BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    nprog = tl.num_programs(0)
    pid = tl.program_id(0)
    for row in range(pid, K, nprog):
        k_base = row.to(tl.int64) * K
        for n0 in range(0, N, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            cum = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for k0 in range(0, K, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K)
                mask = mask_n[:, None] & (offs_k[None, :] < K)
                x = tl.load(X + k_base + offs_k[None, :] * N + offs_n[:, None],
                            mask=mask, other=0.0).to(tl.float32)
                cum += tl.sum(x, axis=1)
            x = tl.load(X + k_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            out = cum * tl.sigmoid(x)
            tl.store(Out + k_base + offs_n, out.to(Out.dtype.element_ty), mask=mask_n)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[1]
        K = x.numel() // N
        BLOCK_N = 64
        BLOCK_K = 64
        _cumsum_mish_kernel[(256,)](x, out, N, K,
                                    BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
