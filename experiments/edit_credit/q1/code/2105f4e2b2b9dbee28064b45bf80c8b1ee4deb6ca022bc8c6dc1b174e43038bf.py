import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_eq_masked_fill_kernel(
    x_ptr, out_ptr, n_elem,
    mask_value, BLOCK: tl.constexpr,
):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, n_elem, num_progs * BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < n_elem
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        res = tl.where(x == mask_value, 0.0, x)
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value, dim):
        super().__init__()
        self.mask_value = mask_value
        self.dim = dim

    def forward(self, x):
        out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        n_elem = x.numel()
        BLOCK = 1024
        grid = (256,)
        _squeeze_eq_masked_fill_kernel[grid](
            x, out, n_elem,
            self.mask_value, BLOCK=BLOCK,
        )
        return torch.squeeze(out, dim=self.dim)
