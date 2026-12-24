import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_topk_kernel(X, OUT,
                       max_value,
                       W, K,
                       BLOCK_W: tl.constexpr,
                       BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    offs_w = tl.arange(0, BLOCK_W)
    x = tl.load(X + row * W + offs_w)
    x = tl.minimum(x, max_value)
    offs_k = tl.arange(0, BLOCK_K)
    out = tl.zeros((BLOCK_K,), dtype=x.dtype)
    for j in tl.static_range(BLOCK_K):
        m = tl.max(x)
        out = tl.where(offs_k == j, m, out)
        x = tl.where(offs_w == tl.argmax(x, 0), float('-inf'), x)
    tl.store(OUT + row * K + offs_k, out)


class ModelNew(torch.nn.Module):
    def __init__(self, max_value, k):
        super().__init__()
        self.max_value = max_value
        self.k = k

    def forward(self, x):
        B, H, W = x.shape
        K = self.k
        out = torch.empty((B, H, K), device=x.device, dtype=x.dtype)
        x2 = x.reshape(B * H, W)
        out2 = out.reshape(B * H, K)
        BLOCK_W = triton.next_power_of_2(W)
        BLOCK_K = triton.next_power_of_2(K)
        _clamp_topk_kernel[(B * H,)](
            x2, out2,
            self.max_value,
            W, K,
            BLOCK_W=BLOCK_W,
            BLOCK_K=BLOCK_K,
        )
        return out
