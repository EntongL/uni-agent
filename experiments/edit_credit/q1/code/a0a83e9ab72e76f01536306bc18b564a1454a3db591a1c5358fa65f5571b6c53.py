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

    # Load bool values as int8 (0/1).
    xb = tl.load(x_ptr + offsets, mask=mask, other=0).to(tl.int8)
    # logical_not: invert 0/1.
    ln = (1 - xb)
    # promote to float32 and fmod by scalar mod_value.
    xf = ln.to(tl.float32)
    res = tl.math.fmod(xf, tl.full((), mod_value, tl.float32))

    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super().__init__()
        self.mod_value = float(mod_value)
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)

        if n_elements <= 0:
            return out
        # Choose a block size that comfortably covers the tensor; keep grid small.
        bs = 128
        while bs < n_elements and bs < 4096:
            bs = bs * 2
        grid = (triton.cdiv(n_elements, bs),)

        _logical_not_fmod_kernel[grid](
            x,
            out,
            n_elements,
            self.mod_value,
            BLOCK_SIZE=bs,
        )
        return out
