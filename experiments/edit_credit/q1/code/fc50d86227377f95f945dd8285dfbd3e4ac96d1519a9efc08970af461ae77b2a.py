import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_fmod_kernel(
    x_ptr,
    out_ptr,
    mod1,
    mod2,
    mod3,
    n_elements,
    BLOCK: tl.constexpr,
):
    # y = fmod( where(x > mod1, mod2, x), mod3 )
    # fmod(a, b) = a - b * trunc(a / b); trunc via int cast.
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    chunk = tl.cdiv(n_elements, nprogs)
    start = pid * chunk
    end = tl.minimum(start + chunk, n_elements)

    for off0 in range(start, end, BLOCK):
        offs = off0 + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        x = tl.where(x > mod1, mod2, x)
        q = (x / mod3).to(tl.int32).to(tl.float32)
        y = x - q * mod3
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, mod1, mod2, mod3, mod4, mod5, mod6, mod7):
        super().__init__()
        self.mod1 = mod1
        self.mod2 = mod2
        self.mod3 = mod3
        self.mod4 = mod4
        self.mod5 = mod5
        self.mod6 = mod6
        self.mod7 = mod7

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _where_fmod_kernel[grid](
            x, out,
            self.mod1, self.mod2, self.mod3,
            n_elements,
            BLOCK=BLOCK,
        )
        return out
