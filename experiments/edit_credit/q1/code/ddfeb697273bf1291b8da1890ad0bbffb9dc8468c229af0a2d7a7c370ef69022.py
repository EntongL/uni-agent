import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(
    x_ptr,
    out_ptr,
    dividend,
    divisor,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    x = tl.load(x_ptr + offs, mask=mask)
    d = dividend.to(tl.float32)
    r = divisor.to(tl.float32)

    # C fmod semantics: fmod(x, d) = x - d * trunc(x / d)
    q_div = x / d
    q = tl.where(q_div >= 0, tl.floor(q_div), tl.ceil(q_div))
    fmod_val = x - d * q
    result = fmod_val >= r

    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super(ModelNew, self).__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        n = x.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _fmod_ge_kernel[grid](
            x,
            out,
            self.dividend,
            self.divisor,
            n,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
