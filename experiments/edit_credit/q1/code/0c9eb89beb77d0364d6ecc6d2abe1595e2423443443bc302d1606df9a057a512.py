import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(x_ptr, out_ptr, n_elements, dividend, divisor,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x_f = x.to(tl.float32)
    div = tl.full((), dividend, dtype=tl.float32)
    dvr = tl.full((), divisor, dtype=tl.float32)
    # fmod(x, dividend) == x - dividend * trunc(x / dividend)
    fmod_val = x_f - div * tl.math.trunc(x_f / div)
    ge_val = fmod_val >= dvr
    tl.store(out_ptr + offsets, ge_val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        if n_elements == 0:
            return out
        x = x.contiguous()
        out = out.view(-1)
        x_flat = x.view(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _fmod_ge_kernel[grid](x_flat, out, n_elements, self.dividend, self.divisor,
                              BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)
