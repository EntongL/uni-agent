import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_topk_kernel(x_ptr, out_ptr,
                       W, K,
                       max_value,
                       BLOCK_W: tl.constexpr,
                       BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    x_base = x_ptr + row * W
    offs_w = tl.arange(0, BLOCK_W)
    offs_k = tl.arange(0, BLOCK_K)
    mask_w = offs_w < W
    mask_k = offs_k < K

    x = tl.load(x_base + offs_w, mask=mask_w, other=float('-inf'))
    x = tl.minimum(x, max_value)

    out_base = out_ptr + row * K
    for kk in tl.static_range(BLOCK_K):
        m = tl.max(x)
        tl.store(out_base + kk, m)
        x = tl.where(offs_w == tl.argmax(x, axis=0), float('-inf'), x)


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
        grid = (B * H,)
        _clamp_topk_kernel[grid](x2, out2, W, K, self.max_value,
                                 BLOCK_W=triton.next_power_of_2(W),
                                 BLOCK_K=triton.next_power_of_2(K))
        return out
