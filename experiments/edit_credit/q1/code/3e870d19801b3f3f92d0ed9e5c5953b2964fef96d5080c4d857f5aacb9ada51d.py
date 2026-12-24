import torch
import triton
import triton.language as tl


@triton.jit
def _ln_fmod_kernel(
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

    # Load bool values; move to int1 then int32 for arithmetic.
    xb = tl.load(x_ptr + offsets, mask=mask, other=0).to(tl.int1)
    xi = xb.to(tl.int32)

    # logical_not on the original bool element: True(1) -> 0, False(0) -> 1
    ln = 1 - xi

    # torch promotes the bool logical_not result to fp32 before fmod scalar.
    a = ln.to(tl.float32)
    bf = mod_value

    # torch.fmod == C fmod == a - trunc(a/b)*b  (elementwise, b positive scalar here)
    q = tl.math.trunc(a / bf)
    res = a - q * bf

    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super().__init__()
        self.mod_value = float(mod_value)
        self.input_size = int(input_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        n = xc.numel()
        out = torch.empty(xc.shape, dtype=torch.float32, device=xc.device)
        if n > 0:
            BLOCK_SIZE = triton.next_power_of_2(n)
            _npow2 = int(BLOCK_SIZE)
            grid = ((n + _npow2 - 1) // _npow2,)
            _ln_fmod_kernel[grid](xc, out, n, self.mod_value, BLOCK_SIZE=_npow2)
        return out
