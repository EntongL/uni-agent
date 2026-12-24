import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_add_kernel(x_ptr, out_ptr, mean_ptr,
                             N, R,
                             BLOCK_R: tl.constexpr):
    # x is the original 4D tensor (N, C, H, W) in row-major order.
    # After nn.Flatten() each row of length R = C*H*W is contiguous, so the
    # flattened tensor's row `row` starts at x_ptr + row * R.  The reduction
    # (mean over dim=1 of the flattened tensor) plus the scalar add all happen
    # here in Triton.
    row = tl.program_id(0)
    base = x_ptr + row * R
    acc = tl.zeros((BLOCK_R,), dtype=x_ptr.dtype.element_ty)
    for start in range(0, R, BLOCK_R):
        offs = start + tl.arange(0, BLOCK_R)
        mask = offs < R
        val = tl.load(base + offs, mask=mask, other=0.0)
        acc += val
    res = tl.sum(acc) / R
    res = res + tl.load(mean_ptr)
    tl.store(out_ptr + row, res)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        # Compute the flattened (N, R) geometry from the original 4D shape.
        # x is contiguous, so row `row` of the flattened tensor maps to
        # x_ptr + row * R with R = prod(shape[1:]) = C*H*W.  No torch op is
        # needed for the flatten; the mean reduction and scalar add are done
        # entirely inside the Triton kernel below.
        shape = x.shape
        N = shape[0]
        R = 1
        for d in shape[1:]:
            R = R * d
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        BLOCK_R = 1024
        _flatten_mean_add_kernel[(N,)](x, out, self.mean, N, R, BLOCK_R=BLOCK_R)
        return out
