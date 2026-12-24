import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out, N, K,
                        BLOCK_R: tl.constexpr, BLOCK_K: tl.constexpr):
    # x: (B, I, K) contiguous, cumsum along last dim (K) then mish.
    # Each program owns a fixed number of K-rows, looping over rows.
    nprog = tl.num_programs(0)
    pid = tl.program_id(0)
    r_offs = tl.arange(0, BLOCK_R)
    k_offs = tl.arange(0, BLOCK_K)
    for r0 in range(pid * BLOCK_R, N, nprog * BLOCK_R):
        base = (r0 + r_offs)[:, None] * K + k_offs[None, :]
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
        BLOCK_R = max(1, 1024 // BLOCK_K)
        _cumsum_mish_kernel[(256,)](x, out, N, K,
                                    BLOCK_R=BLOCK_R, BLOCK_K=BLOCK_K)
        return out
