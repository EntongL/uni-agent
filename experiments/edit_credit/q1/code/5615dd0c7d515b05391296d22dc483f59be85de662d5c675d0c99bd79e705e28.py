import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_fmod_kernel(X, OUT, n_elements, mod_value, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xb = tl.load(X + offs, mask=mask)
    # logical_not on bool: True -> False(0), False -> True(1)
    # interpret bool as 0/1 float; not(x) == 1 - x
    x01 = xb.to(tl.int8)  # 0/1
    not01 = (1 - x01).to(tl.float32)
    # fmod(not01, mod_value); not01 in {0,1}, mod_value scalar float
    a = not01
    b = mod_value
    # IEEE fmod via remainder reduction: a - floor(a/b)*b, correct sign of a
    # values are nonnegative here but keep robust for general positive b
    q = tl.floor(a / b)
    res = a - q * b
    # handle exact-multiple edge where floating gives q slightly high
    res = tl.where(res == b, a, res)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super().__init__()
        self.mod_value = float(mod_value)
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        if n_elements == 0:
            return out
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _logical_not_fmod_kernel[grid](x, out, n_elements, self.mod_value, BLOCK_SIZE=BLOCK_SIZE)
        return out
