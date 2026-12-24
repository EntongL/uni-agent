import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_log_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # isneginf: True (1.0) where x == -inf, else 0.0
    isneg = tl.where(x == float("-inf"), 1.0, 0.0)
    y = tl.log(isneg)
    tl.store(out_ptr + offsets, y, mask=mask)


def _isneginf_log(x: torch.Tensor) -> torch.Tensor:
    x = x.contiguous()
    out = torch.empty_like(x, dtype=torch.float32, device=x.device)
    n = x.numel()
    BLOCK_SIZE = 1024
    NUM_PROGS = 256
    grid = (NUM_PROGS,)
    _isneginf_log_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _isneginf_log(x)
