import torch
import triton
import triton.language as tl


@triton.jit
def _amax_masked_fill_kernel(X, Out, N, mask_value, max_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = X + pid * N
    obase = Out + pid * N

    # Pass 1: compute the plane max.
    m = tl.full([BLOCK], float('-inf'), dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        v = tl.load(base + idx, mask=mask, other=float('-inf'))
        m = tl.maximum(m, v)
    threshold = tl.max(m) * max_value

    # Pass 2: masked fill.
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        v = tl.load(base + idx, mask=mask, other=0.0)
        out = tl.where(v > threshold, mask_value, v)
        tl.store(obase + idx, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, mask_value, max_value):
        super().__init__()
        self.mask_value = mask_value
        self.max_value = max_value

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        C = x.shape[1]
        N = x.shape[2] * x.shape[3]
        out = torch.empty_like(x)
        planes = B * C
        _amax_masked_fill_kernel[(planes,)](
            x, out, N, self.mask_value, self.max_value, BLOCK=1024
        )
        return out
