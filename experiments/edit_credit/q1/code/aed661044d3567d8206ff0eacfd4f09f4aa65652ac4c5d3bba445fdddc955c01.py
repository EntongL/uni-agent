import torch
import triton
import triton.language as tl


@triton.jit
def _isnan_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    # Fixed grid of 256 programs; each program loops over its tiles. This keeps
    # the grid bounded (a cdiv grid can exceed 65535 programs and fail with an
    # invalid coreDim) and matches the mandated elementwise launch pattern.
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for start in range(pid, n_elements, num_programs * BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(X + offsets, mask=mask)
        # IEEE-754: a value is NaN iff it is not equal to itself. Never fires on
        # +/-inf or finite values, matching torch.isnan. Result dtype is bool,
        # matching the reference's torch.isnan output (torch.bool).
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
        grid = (256,)
        _isnan_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
