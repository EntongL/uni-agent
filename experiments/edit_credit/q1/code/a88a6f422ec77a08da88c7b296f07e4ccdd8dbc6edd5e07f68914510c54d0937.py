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
    # Load bool element; cast straight to fp32 (True -> 1.0, False -> 0.0).
    xb_f = tl.load(X + offsets, mask=mask, other=0).to(tl.float32)
    # logical_not(x) as a float: 1.0 where x was False, 0.0 where x was True.
    nv = 1.0 - xb_f
    # Reference then applies torch.fmod(that_bool, mod_value) which promotes to fp32.
    res = tl.fmod(nv, mod_value)
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super(ModelNew, self).__init__()
        self.mod_value = float(mod_value)
        self.input_tensor = torch.nn.Parameter(torch.FloatTensor(input_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n_elements = xc.numel()
        if n_elements == 0:
            return out
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ln_fmod_kernel[grid](
            xc,
            out,
            n_elements,
            self.mod_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
