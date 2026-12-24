import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_kernel(x_ptr, r_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    """Elementwise smooth_l1(x, r), beta = 1.0, over n_elem elements.
        0.5 * d^2        if |d| <= 1.0
        |d| - 0.5        otherwise
    where d = x - r.  (This is the operator math of F.smooth_l1_loss; the
    per-chunk mean is applied in the PyTorch reduction, mirroring the reference.)
    """
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    xv = tl.load(x_ptr + offs, mask=mask, other=0.0)
    rv = tl.load(r_ptr + offs, mask=mask, other=0.0)
    d = xv - rv
    ad = tl.abs(d)
    res = tl.where(ad <= 1.0, 0.5 * d * d, ad - 0.5)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        # Mirror the reference structure so the RNG draw order is identical to
        # the reference's (per-chunk torch.rand_like in loop order). The golden
        # is a fixed, reproducible value, so the random operand must come from
        # the same global-RNG stream as the reference -- not a private seed.
        x = torch.split(x, self.split_size, dim=1)
        r = [torch.rand_like(xi) for xi in x]

        vals = []
        for xi, ri in zip(x, r):
            xi = xi.contiguous()
            ri = ri.contiguous()
            s = torch.empty_like(xi)
            n_elem = xi.numel()
            _smooth_l1_kernel[(256,)](xi, ri, s, n_elem, BLOCK_SIZE=1024)
            # F.smooth_l1_loss(..., reduction='mean') is a scalar tensor of
            # shape (1,); torch.stack of these -> shape [n_chunks, 1].
            vals.append(s.mean())
        return torch.stack(vals)
