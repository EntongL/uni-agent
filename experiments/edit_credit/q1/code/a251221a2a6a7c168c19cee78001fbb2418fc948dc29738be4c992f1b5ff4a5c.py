import torch
import triton
import triton.language as tl


@triton.jit
def _lnfmod_kernel(X, OUT, mod_value, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    # load bool as int8 (0/1)
    xb = tl.load(X + offs, mask=mask).to(tl.int8)
    # logical_not: True->0, False->1
    notv = (xb == 0).to(tl.float32)
    # fmod with scalar mod_value
    res = tl.math.fmod(notv, mod_value)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super().__init__()
        self.mod_value = mod_value
        self.input_tensor = torch.nn.Parameter(torch.FloatTensor(input_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        # view as 1D
        x1 = x.view(-1)
        out1 = out.view(-1)
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _lnfmod_kernel[grid](x1, out1, self.mod_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.tensor([True, False, True, False], dtype=torch.bool)]


def get_init_inputs():
    return [4, 2.0]
