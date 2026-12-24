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
    # torch.eq(x, y) then clamp(min=0,max=1): value is exactly 1.0 where x==y else 0.0,
    # already inside [0,1]; emit float32 directly so no DT_BOOL clamp op is lowered on NPU.
    eqb = (x == y)
    res = tl.where(eqb, 1.0, 0.0).to(tl.float32)
    tl.store(Out + offsets, res, mask=mask)


def _run_eq_clamp(x, y):
    xc = x.contiguous()
    yc = y.contiguous()
    out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    n_elements = x.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    _eq_clamp_kernel[grid](xc, yc, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out


class Model(torch.nn.Module):
    def __init__(self, threshold):
        super(Model, self).__init__()
        self.threshold = threshold

    def forward(self, x, y):
        return _run_eq_clamp(x, y)


class ModelNew(Model):
    def __init__(self, threshold):
        super().__init__(threshold)
