import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_eq_masked_fill_kernel(
    x_ptr, out_ptr, n_elem,
    s0, s1, s2, s3,
    mask_value, BLOCK: tl.constexpr,
):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, n_elem, num_progs * BLOCK):
        i = off + tl.arange(0, BLOCK)
        mask = i < n_elem
        d1 = i // s1
        r = i - d1 * s1
        d2 = r // s2
        r2 = r - d2 * s2
        d3 = r2
        addr = d1 * s0 + d2 * s1 + d3 * s2
        x = tl.load(x_ptr + addr, mask=mask, other=0.0)
        res = tl.where(x == mask_value, 0.0, x)
        tl.store(out_ptr + i, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value, dim):
        super().__init__()
        self.mask_value = mask_value
        self.dim = dim

    def forward(self, x):
        s0, s1, s2, s3 = x.shape
        out_shape = (s1, s2, s3)
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        n_elem = out.numel()
        BLOCK = 1024
        grid = (256,)
        _squeeze_eq_masked_fill_kernel[grid](
            x, out, n_elem,
            s0, s1, s2, s3,
            self.mask_value, BLOCK=BLOCK,
        )
        return out
