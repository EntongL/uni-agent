import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_mean_kernel(x_ptr, out_ptr,
                         R, D,
                         BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + pid * D + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    mean = tl.sum(e, 0) / s / D
    tl.store(out_ptr + pid, mean)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        D = x.size(self.dim)
        # Move the softmax/mean dimension to the last axis, flatten the rest.
        x2 = x.movedim(self.dim, -1)
        R = x2.numel() // D
        out = torch.empty(R, dtype=x.dtype, device=x.device)
        BLOCK_D = triton.next_power_of_2(D)
        _softmax_mean_kernel[(R,)](x2, out, R, D, BLOCK_D=BLOCK_D)
        # Restore the original shape with the dim axis reduced.
        target_shape = list(x.shape)
        del target_shape[self.dim]
        return out.reshape(target_shape)
