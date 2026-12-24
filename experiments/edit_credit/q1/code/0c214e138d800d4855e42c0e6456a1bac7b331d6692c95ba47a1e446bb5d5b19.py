import torch
import triton
import triton.language as tl


@triton.jit
def _ln_fmod_kernel(
    X,
    OUT,
    n_elements,
    mod_value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    # load bool as int8-equivalent: bool tensor element is 1 byte.
    xb = tl.load(X + offsets, mask=mask)
    # logical_not: True where input was False (== 0), else False
    nv_bool = (xb == 0)
    nv = nv_bool.to(tl.float32)
    res = tl.fmod(nv, mod_value)
    tl.store(OUT + offsets, res, mask=mask)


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
        # number of programs covers all elements; elementwise single-tile pass
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ln_fmod_kernel[grid](
            x,
            out,
            n_elements,
            self.mod_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
