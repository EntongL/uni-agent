import torch
import triton
import triton.language as tl


@triton.jit
def _isnan_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # IEEE-754: a value is NaN iff it is not equal to itself. This never fires
    # on +/-inf or finite values, matching torch.isnan exactly. The result is a
    # boolean tensor, matching the reference's torch.isnan dtype (torch.bool).
    isnan = x != x
    tl.store(Y + offsets, isnan, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n_elements = x.numel()
        y = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        if n_elements == 0:
            return y
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isnan_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
