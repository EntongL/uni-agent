import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_max_kernel(X_ptr, OUT_ptr,
                          min_val,
                          BN: tl.constexpr,
                          K):
    pid_m = tl.program_id(0)
    offs_m = pid_m
    offs_k = tl.arange(0, BN)
    mask_k = offs_k < K
    x = tl.load(X_ptr + offs_m * K + offs_k, mask=mask_k, other=float('-inf'))
    x = tl.maximum(x, min_val)
    res = tl.max(x, axis=0)
    tl.store(OUT_ptr + offs_m, res)


class ModelNew(nn.Module):
    def __init__(self, input_size, min_value):
        super().__init__()
        self.input_size = input_size
        self.min_value = min_value

    def forward(self, x):
        K = self.input_size
        M = x.shape[0]
        BN = triton.next_power_of_2(K)
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        _clamp_min_max_kernel[(M,)](x, out, self.min_value, BN=BN, K=K)
        return out
