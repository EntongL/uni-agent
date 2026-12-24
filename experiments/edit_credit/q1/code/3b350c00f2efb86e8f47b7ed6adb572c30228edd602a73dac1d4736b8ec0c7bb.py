import torch
import triton
import triton.language as tl


@triton.jit
def _roll_pow_kernel(x_ptr, out_ptr, shift, dim, n_elements,
                     BLOCK: tl.constexpr):
    # x is a tensor with shape (N, 5, 5); dim is the roll dimension.
    # For each output element at flat index o, the source index along `dim`
    # is ((pos + shift) mod size) for that dimension.
    # We process the tensor as a flat 1D array and compute the per-dim
    # coordinates on the fly.
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, n_elements, tl.num_programs(0) * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n_elements

        # Decompose flat index into (d0, d1, d2) for shape (N, 5, 5).
        d2 = idx % 5
        tmp = idx // 5
        d1 = tmp % 5
        d0 = tmp // 5

        # Apply roll: source position along dim = (pos + shift) mod size
        if dim == 0:
            sd0 = (d0 + shift) % N
            sd1 = d1
            sd2 = d2
        elif dim == 1:
            sd0 = d0
            sd1 = (d1 + shift) % 5
            sd2 = d2
        else:
            sd0 = d0
            sd1 = d1
            sd2 = (d2 + shift) % 5

        src = (sd0 * 5 + sd1) * 5 + sd2
        val = tl.load(x_ptr + src, mask=mask, other=0.0)
        out = val * val
        tl.store(out_ptr + idx, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift, dim):
        super(ModelNew, self).__init__()
        self.shift = shift
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 128
        grid = (256,)
        _roll_pow_kernel[grid](
            x, out, self.shift, self.dim, n_elements,
            N=x.shape[0], BLOCK=BLOCK,
        )
        return out
