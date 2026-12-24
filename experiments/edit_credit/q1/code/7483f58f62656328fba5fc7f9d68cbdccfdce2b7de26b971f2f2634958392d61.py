import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out,
                        K,
                        BLOCK_K: tl.constexpr):
    # x: (B, I, K) contiguous, K the longest (last) dim.
    # Compute the cumulative sum along the last dim (K) for each (B, I) row,
    # then apply mish = x * sigmoid(x) elementwise.
    nprog = tl.num_programs(0)
    pid = tl.program_id(0)
    for r0 in range(pid * BLOCK_K, K, nprog * BLOCK_K):
        offs = r0 + tl.arange(0, BLOCK_K)
        m = offs < K
        row = tl.load(X + offs, mask=m, other=0.0).to(tl.float32)
        total = tl.sum(row, axis=0)
        for j0 in range(0, K, BLOCK_K):
            o = j0 + tl.arange(0, BLOCK_K)
            mo = o < K
            x = tl.load(X + o, mask=mo, other=0.0).to(tl.float32)
            prefix = tl.sum(tl.where(o < r0, x, 0.0), axis=0)
            out = total - prefix + x
            tl.store(Out + o, out.to(Out.dtype.element_ty), mask=mo)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        K = x.shape[-1]
        BLOCK_K = 64
        _cumsum_mish_kernel[(256,)](x, out, K, BLOCK_K=BLOCK_K)
        return out
