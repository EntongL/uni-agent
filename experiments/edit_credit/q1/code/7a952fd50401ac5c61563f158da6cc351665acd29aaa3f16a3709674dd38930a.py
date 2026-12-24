import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_max_kernel(X_ptr, OUT_ptr,
                          min_val,
                          BN: tl.constexpr,
                          K):
    row = tl.program_id(0)
    cols = tl.arange(0, BN)
    mask = cols < K
    x = tl.load(X_ptr + row * K + cols, mask=mask)
    x = tl.maximum(x, min_val)
    res = tl.max(x, axis=0)
    tl.store(OUT_ptr + row, res)


class ModelNew(nn.Module):
    def __init__(self, input_size, min_value):
        super().__init__()
        self.input_size = input_size
        self.min_value = min_value

    def forward(self, x):
        x = x.contiguous()
        K = x.shape[self.input_size]
        # output shape: x with dim self.input_size removed
        out_shape = list(x.shape)
        del out_shape[self.input_size]
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        # Number of rows = product of all dims except the reduced dim
        # For simple 2D case: rows = x.shape[0]
        rows = x.numel() // K
        BN = triton.next_power_of_2(K)
        _clamp_min_max_kernel[(rows,)](x, out, self.min_value, BN=BN, K=K)
        return out
