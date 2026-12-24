import torch
import triton
import triton.language as tl


@triton.jit
def _where_fmod_kernel(x_ptr, out_ptr, mod1, mod2, mod3, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for base in range(pid * BLOCK, n, npg * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        x = tl.where(x > mod1, mod2, x)
        x = tl.fmod(x, mod3)
        tl.store(out_ptr + offs, x, mask=mask)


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
        out = torch.empty_like(x)
        n = x.numel()
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        BLOCK = 1024
        grid = (256,)
        _where_fmod_kernel[grid](
            x_flat,
            out_flat,
            float(self.mod1),
            float(self.mod2),
            float(self.mod3),
            n,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
