import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_max_2d_kernel(X_ptr, OUT_ptr,
                             MIN_VAL,
                             K,
                             BN: tl.constexpr):
    pid = tl.program_id(0)
    offs_reduce = tl.arange(0, BN)
    mask = offs_reduce < K
    x_ptrs = X_ptr + pid * K + offs_reduce
    x = tl.load(x_ptrs, mask=mask, other=float('-inf'))
    x = tl.maximum(x, MIN_VAL)
    res = tl.max(x, axis=0)
    tl.store(OUT_ptr + pid, res)


class ModelNew(nn.Module):
    def __init__(self, input_size, min_value):
        super().__init__()
        self.input_size = input_size
        self.min_value = min_value

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        reduce_dim = self.input_size
        reduce_size = shape[reduce_dim]
        # Compute output shape (remove reduce_dim)
        out_shape = shape[:reduce_dim] + shape[reduce_dim+1:]
        out_numels = 1
        for s in out_shape:
            out_numels *= s
        if out_numels == 0:
            out_numels = 1
        out_flat = torch.empty(out_numels, dtype=x.dtype, device=x.device)
        BN = triton.next_power_of_2(reduce_size)
        # Move reduce_dim to last, then reshape to 2D (out_numels, reduce_size)
        if reduce_dim != len(shape) - 1:
            x_moved = torch.movedim(x, reduce_dim, -1).contiguous()
        else:
            x_moved = x
        x_2d = x_moved.reshape(-1, reduce_size)
        M = x_2d.shape[0]
        _clamp_min_max_2d_kernel[(M,)](
            x_2d, out_flat,
            self.min_value,
            reduce_size,
            BN=BN,
        )
        if out_shape:
            return out_flat.view(out_shape)
        else:
            return out_flat.view(())
