import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_max_kernel(X_ptr, OUT_ptr,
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
        # x shape: (batch_size, input_size), reduce_dim = self.input_size = 1
        # clamp_min then max along dim=1
        # x is (M, K) row-major, out[m] = max_k clamp_min(x[m,k])
        K = x.size(self.input_size)
        M = x.numel() // K
        out = torch.empty(M, dtype=x.dtype, device=x.device)
        BN = triton.next_power_of_2(K)
        _clamp_min_max_kernel[(M,)](
            x, out, self.min_value, K, BN=BN,
        )
        return out
