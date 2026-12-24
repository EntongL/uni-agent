import torch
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
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num_programs * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        sel = tl.where(x > mod1, mod2, x)
        # True C-style fmod (toward-zero truncation), sign follows the dividend.
        q = tl.where(sel >= 0, tl.floor(sel / mod3), tl.ceil(sel / mod3))
        res = sel - q * mod3
        tl.store(out_ptr + offsets, res, mask=mask)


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
        x = torch.as_tensor(x)
        x = x.contiguous()
        n = x.numel()
        out = torch.empty_like(x)
        BLOCK = 1024
        grid = (256,)
        _where_fmod_kernel[grid](
            x,
            out,
            self.mod1,
            self.mod2,
            self.mod3,
            n,
            BLOCK=BLOCK,
        )
        return out
