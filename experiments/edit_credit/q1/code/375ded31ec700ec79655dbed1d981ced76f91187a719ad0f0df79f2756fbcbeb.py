import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out, N, K,
                        BLOCK_K: tl.constexpr):
    # x: (B, I, K) contiguous. cumsum along the last dim (K) then mish.
    # One program handles a fixed number of full K-rows, looping over rows.
    nprog = tl.num_programs(0)
    pid = tl.program_id(0)
    k_offs = tl.arange(0, BLOCK_K)
    for r0 in range(pid * BLOCK_K, N, nprog * BLOCK_K):
        row_offs = r0 + tl.arange(0, BLOCK_K)
        base = row_offs[:, None] * K + k_offs[None, :]
        x = tl.load(X + base).to(tl.float32)
        c = tl.cumsum(x, axis=1)
        out = c * tl.sigmoid(c)
        tl.store(Out + base, out.to(Out.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        K = x.shape[-1]
        N = x.numel() // K
        BLOCK_K = K
        _cumsum_mish_kernel[(256,)](x, out, N, K, BLOCK_K=BLOCK_K)
        return out
