import torch
import triton
import triton.language as tl


@triton.jit
def _ln_fmod_kernel(XI, OUT, MOD_F, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    b = tl.load(XI + offs, mask=mask, other=0)
    ln1 = 1 - b
    lf = ln1.to(tl.float32)
    q = tl.floor(lf / MOD_F)
    res = lf - q * MOD_F
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super().__init__()
        self.mod_value = float(mod_value)
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        numel = x.numel()
        dev = x.device
        flat_i8 = x.reshape(-1).to(torch.int8).contiguous()
        out_flat = torch.empty((numel,), dtype=torch.float32, device=dev)
        if numel == 0:
            return out_flat.reshape(x.shape)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        mod_f = float(self.mod_value)
        _ln_fmod_kernel[grid](flat_i8, out_flat, mod_f, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out_flat.reshape(x.shape)
