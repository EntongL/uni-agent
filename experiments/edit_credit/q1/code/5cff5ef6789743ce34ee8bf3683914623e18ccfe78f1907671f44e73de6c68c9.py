import torch
import triton
import triton.language as tl


@triton.jit
def _ln_fmod_kernel(X, OUT, MOD_VAL, N, BLOCK_SIZE: tl.constexpr):
    # Each program handles one flat tile of the (contiguous) input tensor.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # Load raw element; cast to float32 up-front so logical_not is a
    # well-defined numeric zero-test regardless of the source bit width.
    x = tl.load(X + offs, mask=mask)
    xf = x.to(tl.float32)

    # torch.logical_not(x) == (x == 0)  -> 1.0 where falsy, 0.0 where truthy.
    ln_bool = (xf == 0.0)
    lnf = ln_bool.to(tl.float32)

    # torch.fmod(logical_not(x), mod_value); reference promotes to float32.
    res = tl.fmod(lnf, MOD_VAL)

    tl.store(OUT + offs, res, mask=mask)


def _launch(x: torch.Tensor, mod_value: float) -> torch.Tensor:
    xf = x.contiguous()
    n = xf.numel()
    out = torch.empty(xf.shape, dtype=torch.float32, device=xf.device)

    if n == 0:
        return out

    BLOCK_SIZE = 128
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _ln_fmod_kernel[grid](xf, out, float(mod_value), n, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super(ModelNew, self).__init__()
        self.mod_value = mod_value
        self.input_tensor = torch.nn.Parameter(torch.FloatTensor(input_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _launch(x, self.mod_value)
