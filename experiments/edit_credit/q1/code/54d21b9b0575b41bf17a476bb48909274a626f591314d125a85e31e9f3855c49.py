import torch
import triton
import triton.language as tl


@triton.jit
def _where_fmod_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    mod1,
    mod2,
    mod3,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    for start in range(pid * BLOCK, n_elements, tl.num_programs(0) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        x = tl.where(x > mod1, mod2, x)
        xi = x.to(tl.int32)
        mi = mod3.to(tl.int32)
        q = xi // mi
        x = x - q.to(x.dtype) * mod3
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
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        if n_elements == 0:
            return out
        BLOCK = 1024
        grid = (256,)
        _where_fmod_kernel[grid](
            x,
            out,
            n_elements,
            self.mod1,
            self.mod2,
            self.mod3,
            BLOCK=BLOCK,
        )
        return out
