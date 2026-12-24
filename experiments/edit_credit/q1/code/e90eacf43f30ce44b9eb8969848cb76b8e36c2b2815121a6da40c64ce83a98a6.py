import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_max_kernel(X_ptr, OUT_ptr,
                          min_val,
                          BN: tl.constexpr,
                          REDUCE_DIM_SIZE):
    pid = tl.program_id(0)
    offs_reduce = tl.arange(0, BN)
    base = X_ptr + pid * REDUCE_DIM_SIZE
    mask = offs_reduce < REDUCE_DIM_SIZE
    x = tl.load(base + offs_reduce, mask=mask, other=float('-inf'))
    # clamp_min
    x = tl.maximum(x, min_val)
    # reduce max over reduce dim
    res = tl.max(x, axis=0)
    tl.store(OUT_ptr + pid, res)


class ModelNew(nn.Module):
    def __init__(self, input_size, min_value):
        super().__init__()
        self.input_size = input_size
        self.min_value = min_value

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        reduce_dim = self.input_size
        x_moved = x.movedim(reduce_dim, -1)
        reduce_size = x_moved.shape[-1]
        x_2d = x_moved.reshape(-1, reduce_size)
        M = x_2d.shape[0]

        out_1d = torch.empty((M,), device=x.device, dtype=x.dtype)

        BN = triton.next_power_of_2(reduce_size)
        _clamp_min_max_kernel[(M,)](
            x_2d, out_1d,
            self.min_value,
            BN=BN,
            REDUCE_DIM_SIZE=reduce_size,
        )

        out_shape = list(shape)
        del out_shape[reduce_dim]
        result = out_1d.reshape(out_shape) if out_shape else out_1d.reshape(())
        return result
