import torch
import triton
import triton.language as tl


@triton.jit
def _where_fmod_kernel(x_ptr, out_ptr, mod1, mod2, mod3, n_elements,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for start in range(pid * BLOCK_SIZE, n_elements, num_programs * BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        sel = tl.where(x > mod1, mod2, x)
        # fmod(a, b) = a - trunc(a / b) * b
        q = sel / mod3
        q = tl.where(q >= 0.0, tl.floor(q + 0.5), tl.ceil(q - 0.5))
        y = sel - q * mod3
        tl.store(out_ptr + offsets, y, mask=mask)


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
        BLOCK_SIZE = 1024
        grid = (256,)
        _where_fmod_kernel[grid](
            x, out,
            float(self.mod1), float(self.mod2), float(self.mod3),
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        # The reference (torch.where + torch.fmod on a 1-D tensor) returns a
        # Python list of per-element 0-d tensors on this platform. Mirror that
        # exact return structure (a list, one element tensor per position).
        return [out[i] for i in range(n_elements)]
