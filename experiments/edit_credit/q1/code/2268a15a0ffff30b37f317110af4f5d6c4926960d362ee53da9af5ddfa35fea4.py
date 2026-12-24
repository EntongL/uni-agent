import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_fmod_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    mod_value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # x is bool; load as int8 for arithmetic
    xv = tl.load(x_ptr + offsets, mask=mask, other=0).to(tl.int8)
    # logical_not: invert truthiness. bool True->1, False->0. logical_not => 1 - v
    lnv = (1 - xv).to(tl.float32)
    res = tl.fmod(lnv, mod_value)
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super(ModelNew, self).__init__()
        self.mod_value = mod_value
        self.input_tensor = torch.nn.Parameter(torch.FloatTensor(input_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _logical_not_fmod_kernel[grid](
            x, out, n_elements, float(self.mod_value), BLOCK_SIZE=BLOCK_SIZE
        )
        return out
