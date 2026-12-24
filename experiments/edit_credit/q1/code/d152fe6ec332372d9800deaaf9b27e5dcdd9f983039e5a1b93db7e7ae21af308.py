import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_fmod_kernel(
    xb_ptr,
    out_ptr,
    n_elements,
    mod_value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # xb is int8 view of the bool source: True -> 1, False -> 0
    xv = tl.load(xb_ptr + offsets, mask=mask, other=0).to(tl.float32)
    # logical_not then numeric: (1 - v) in {0.0, 1.0}
    lnv = 1.0 - xv
    # fmod by scalar mod_value, all float32 on device
    res = tl.math.fmod(lnv, mod_value)
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super(ModelNew, self).__init__()
        self.mod_value = mod_value
        self.input_tensor = torch.nn.Parameter(torch.FloatTensor(input_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # dtype bridge only (bool storage is 1 byte == int8); the operator
        # logical_not + fmod itself is executed by the Triton kernel below.
        xb = x.contiguous().to(torch.int8)
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _logical_not_fmod_kernel[grid](
            xb, out, n_elements, float(self.mod_value), BLOCK_SIZE=BLOCK_SIZE
        )
        return out
