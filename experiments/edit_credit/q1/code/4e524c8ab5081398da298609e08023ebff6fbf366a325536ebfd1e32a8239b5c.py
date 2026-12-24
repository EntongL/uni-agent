import torch
import triton
import triton.language as tl


@triton.jit
def _ln_fmod_kernel(XU8, OUT, mod_value, n_elements, BLOCK_SIZE: tl.constexpr):
    # XU8 is a uint8 reinterpret of the contiguous bool input (1 byte/elem): True->1, False->0.
    # Using a uint8 pointer avoids a bool-typed tl.load pointer path on the NPU backend.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    b = tl.load(XU8 + offs, mask=mask)          # uint8 in {0,1}
    ln = (1 - b).to(tl.int32)                   # logical_not: True(1)->0, False(0)->1
    xf = ln.to(tl.float32)
    res = tl.fmod(xf, mod_value)                # torch.fmod(logical_not(x), mod_value)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super().__init__()
        self.mod_value = float(mod_value)
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        n_elements = xc.numel()
        out = torch.empty(xc.shape, dtype=torch.float32, device=xc.device)
        if n_elements == 0:
            return out
        xu8 = xc.view(torch.uint8)              # bool -> 1-byte uint8, same storage, no copy
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ln_fmod_kernel[grid](xu8, out, self.mod_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
