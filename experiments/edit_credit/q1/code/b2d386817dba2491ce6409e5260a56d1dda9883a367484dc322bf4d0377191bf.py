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

    # Load bool values as int32 (0/1)
    xb = tl.load(x_ptr + offsets, mask=mask)
    xi = xb.to(tl.int32)

    # logical_not: True(1) -> False(0), False(0) -> True(1)
    ln = (1 - xi)

    # cast to fp32 for fmod
    a = ln.to(tl.float32)

    # torch.fmod == C fmod: a - trunc(a/b)*b
    b = mod_value.to(tl.float32)
    q = tl.math.trunc(a / b)
    res = a - q * b

    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super().__init__()
        self.mod_value = float(mod_value)
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)

        if n == 0:
            return out

        BLOCK_SIZE = 128
        # pick a block size that divides nicely but keep grid small & valid
        # grid must cover n elements
        # choose BLOCK_SIZE so that grid is reasonable
        # For small n use a single block of power-of-two >= n capped.
        if n <= 1024:
            bs = 1
            while bs < n:
                bs *= 2
            BLOCK_SIZE = bs
        else:
            BLOCK_SIZE = 1024

        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _ln_fmod_kernel[grid](x, out, n, self.mod_value, BLOCK_SIZE=BLOCK_SIZE)
        return out
