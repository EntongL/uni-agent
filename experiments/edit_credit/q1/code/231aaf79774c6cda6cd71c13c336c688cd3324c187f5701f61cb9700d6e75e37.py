import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_topk_kernel(X, Out,
                       max_value,
                       H, W, K,
                       BLOCK_W: tl.constexpr,
                       BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    x = X + row * W
    w = tl.arange(0, BLOCK_W)
    wmask = w < W
    vals = tl.load(x + w, mask=wmask, other=float('-inf'))
    vals = tl.minimum(vals, max_value)

    k = tl.arange(0, BLOCK_K)
    kmask = k < K
    out = tl.full((BLOCK_K,), float('-inf'), dtype=vals.dtype)
    for i in range(0, K):
        m = tl.max(tl.where(kmask, vals, float('-inf')))
        out = tl.where(k == i, m, out)
        vals = tl.where(w == tl.argmax(vals, axis=0), float('-inf'), vals)

    o = Out + row * K
    tl.store(o + k, out, mask=kmask)


class ModelNew(torch.nn.Module):
    def __init__(self, max_value, k):
        super().__init__()
        self.max_value = max_value
        self.k = k

    def forward(self, x):
        B, H, W = x.shape
        K = self.k
        out = torch.empty((B, H, K), device=x.device, dtype=x.dtype)
        BLOCK_W = triton.next_power_of_2(W)
        BLOCK_K = triton.next_power_of_2(K)
        _clamp_topk_kernel[(B * H,)](
            x, out,
            self.max_value,
            H, W, K,
            BLOCK_W=BLOCK_W,
            BLOCK_K=BLOCK_K,
        )
        return out
