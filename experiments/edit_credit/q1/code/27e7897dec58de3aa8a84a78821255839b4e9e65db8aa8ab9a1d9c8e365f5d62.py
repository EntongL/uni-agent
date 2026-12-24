import torch
import triton
import triton.language as tl


@triton.jit
def _ln_fmod_kernel(X, OUT, mod_value, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # logical_not on bool: True->0(False), False->1(True)
    ln = tl.logical_not(x)
    # convert to float for fmod
    xf = ln.to(tl.float32)
    res = tl.fmod(xf, mod_value)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super().__init__()
        self.mod_value = float(mod_value)
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_dev = x.device
        x_in = x.contiguous()
        n_elements = x_in.numel()
        out = torch.empty(x_in.shape, dtype=torch.float32, device=x_dev)
        if n_elements == 0:
            return out
        BLOCK_SIZE = 128
        # pad to multiple of BLOCK_SIZE
        total_blocks = triton.cdiv(n_elements, BLOCK_SIZE)
        _ln_fmod_kernel[(total_blocks,)](x_in, out, self.mod_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
