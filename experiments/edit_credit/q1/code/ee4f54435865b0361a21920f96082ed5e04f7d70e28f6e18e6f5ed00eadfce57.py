import torch
import triton
import triton.language as tl


@triton.jit
def _eq_clamp_kernel(X, Y, Out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    y = tl.load(Y + offsets, mask=mask)
    # elementwise equality -> float 1.0/0.0 already inside [0,1]; clamp is a no-op
    eqb = (x == y)
    sel = tl.where(eqb, 1.0, 0.0)
    # force float32 accumulator dtype explicitly, no aclnnClamp lowering on bool
    res = sel.to(tl.float32)
    tl.store(Out + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _eq_clamp_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
