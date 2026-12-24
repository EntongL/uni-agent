import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_max_kernel(X_ptr, OUT_ptr,
                          K,
                          min_value,
                          BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    x = tl.load(X_ptr + row * K + offs_k, mask=mask_k, other=float('-inf'))
    x = tl.maximum(x, min_value)
    # mask out-of-bounds to -inf so they don't affect max
    x = tl.where(mask_k, x, float('-inf'))
    result = tl.max(x, axis=0)
    tl.store(OUT_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, input_size, min_value):
        super().__init__()
        self.input_size = input_size
        self.min_value = min_value

    def forward(self, x):
        x_shape = x.shape
        # x is (batch_size, input_size)
        batch_size = x_shape[0]
        K = x_shape[1]
        out = torch.empty((batch_size,), dtype=x.dtype, device=x.device)
        BLOCK_K = triton.next_power_of_2(K)
        _clamp_min_max_kernel[(batch_size,)](
            x, out,
            K,
            self.min_value,
            BLOCK_K=BLOCK_K,
        )
        return out
