import torch
import torch.nn as nn
import triton
import triton.language as tl

ALPHA: tl.constexpr = 1.6732632423543772
SCALE: tl.constexpr = 1.0507009873554805

@triton.jit
def _selu_linear_mean_kernel(x_ptr, w_ptr, bias_ptr, out_ptr, B, in_feat: tl.constexpr, out_feat: tl.constexpr, BLOCK_I: tl.constexpr):
    pid = tl.program_id(0)
    if pid < B:
        acc = tl.zeros([1, out_feat], dtype=tl.float32)
        for i in range(0, in_feat, BLOCK_I):
            x_chunk = tl.load(x_ptr + pid * in_feat + i + tl.arange(0, BLOCK_I)).to(tl.float32)
            w_chunk = tl.load(w_ptr + tl.arange(0, out_feat)[None, :] * in_feat + (i + tl.arange(0, BLOCK_I))[:, None]).to(tl.float32)
            acc += tl.dot(x_chunk[None, :], w_chunk)
        bias = tl.load(bias_ptr + tl.arange(0, out_feat)).to(tl.float32)
        acc += bias[None, :]
        result = tl.where(acc > 0, SCALE * acc, ALPHA * (tl.exp(acc) - 1))
        row_mean = tl.sum(result, axis=1) / out_feat
        tl.store(out_ptr + pid, row_mean[0])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        _selu_linear_mean_kernel[(256,)](x, self.linear.weight, self.linear.bias, out, x.shape[0], self.linear.in_features, self.linear.out_features, 64)
        return out
