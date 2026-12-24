import torch
import triton
import triton.language as tl


@triton.jit
def _amax_kernel(X, N, mask_value, max_value, BLOCK: tl.constexpr):
    # X: [B, D, H, W] contiguous; N = D*H*W
    b = tl.program_id(0)
    base = b * N
    m = tl.full([1], float('-inf'), dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        vals = tl.load(X + base + idx, mask=mask, other=float('-inf'))
        m = tl.maximum(m, tl.max(vals, axis=0))
    threshold = m * max_value
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        vals = tl.load(X + base + idx, mask=mask, other=float('-inf'))
        out = tl.where(vals > threshold, mask_value, vals)
        tl.store(X + base + idx, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, mask_value, max_value):
        super().__init__()
        self.mask_value = mask_value
        self.max_value = max_value
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        n = x.numel() // batch_size
        BLOCK = 1024
        grid = (batch_size,)
        _amax_kernel[grid](x, n, self.mask_value, self.max_value, BLOCK=BLOCK)
        return x
