import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_isnan_kernel(X_ptr, OUT_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X_ptr + offsets, mask=mask)

    # Step 1: torch.isneginf(x) -> bool tensor (True where x == -inf)
    isneginf = (x == float("-inf"))

    # Step 2: torch.isnan on a bool tensor -> always False
    # bool values are 0 or 1, neither is NaN, so result is always False
    isnan_result = tl.zeros((BLOCK_SIZE,), dtype=tl.int1)

    tl.store(OUT_ptr + offsets, isnan_result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_shape = x.shape
        x_numel = x.numel()
        x_flat = x.reshape(-1)

        out = torch.empty(x_shape, dtype=torch.bool, device=x.device)
        out_flat = out.reshape(-1)

        BLOCK_SIZE = 128
        grid = (triton.cdiv(x_numel, BLOCK_SIZE),)
        _isneginf_isnan_kernel[grid](x_flat, out_flat, x_numel, BLOCK_SIZE=BLOCK_SIZE)

        return out
