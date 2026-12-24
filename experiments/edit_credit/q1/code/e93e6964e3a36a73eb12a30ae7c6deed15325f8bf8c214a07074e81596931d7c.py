import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_kernel(x_ptr, out_ptr, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    base = x_ptr + row * K + offs
    x = tl.load(base, mask=mask, other=float('-inf'))
    x = tl.clamp(x, 0.0, 1.0)
    x = tl.where(mask, x, float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    logsumexp = m + tl.log(s)
    y = x - logsumexp
    tl.store(out_ptr + row * K + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        B = x.size(0)
        K = x.numel() // B
        xf = x.reshape(B, K)
        out = torch.empty((B, K), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _clamp_log_softmax_kernel[(B,)](xf, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
