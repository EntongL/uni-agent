import torch
import triton
import triton.language as tl


@triton.jit
def _add_sinc_kernel(
    x_ptr,
    out_ptr,
    alpha,
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        y = x + alpha
        # torch.sinc(x) = sin(pi*x) / (pi*x), with sinc(0) = 1
        y = tl.where(y == 0.0, 1.0, tl.sin(3.141592653589793 * y) / (3.141592653589793 * y))
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features, alpha):
        super(ModelNew, self).__init__()
        self.alpha = alpha

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _add_sinc_kernel[grid](
            x,
            out,
            self.alpha,
            n_elements,
            BLOCK=BLOCK,
        )
        return out
