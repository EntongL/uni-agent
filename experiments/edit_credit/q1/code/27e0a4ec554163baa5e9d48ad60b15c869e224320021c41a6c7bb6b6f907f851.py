import torch
import triton
import triton.language as tl


@triton.jit
def _where_fmod_kernel(x_ptr, out_ptr, mod1, mod2, mod3, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    np_ = tl.num_programs(0)
    for base in range(pid * BLOCK, n, np_ * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.where(x > mod1, mod2, x)
        z = tl.fmod(y, mod3)
        tl.store(out_ptr + offs, z, mask=mask)


class ModelNew(torch.nn.Module):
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
        n = x.numel()
        out = torch.empty_like(x)
        grid = 256
        _where_fmod_kernel[grid](
            x, out,
            float(self.mod1), float(self.mod2), float(self.mod3),
            n, BLOCK=1024,
        )
        return out
