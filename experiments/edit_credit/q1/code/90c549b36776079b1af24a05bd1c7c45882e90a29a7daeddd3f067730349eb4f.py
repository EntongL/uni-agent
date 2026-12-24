import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_kernel(x_ptr, out_ptr, stride_r, cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < cols
    x = tl.load(x_ptr + pid * stride_r + offs, mask=mask, other=float("-inf"))
    x = tl.clamp(x, 0.0, 1.0)
    m = tl.max(x, 0)
    exp_x = tl.exp(x - m)
    lse = tl.log(tl.sum(exp_x, 0))
    y = x - m - lse
    tl.store(out_ptr + pid * stride_r + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        B, K = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _clamp_log_softmax_kernel[(B,)](x, out, K, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
