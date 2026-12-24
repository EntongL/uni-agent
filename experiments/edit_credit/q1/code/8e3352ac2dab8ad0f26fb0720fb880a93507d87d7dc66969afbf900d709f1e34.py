import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_kernel(
    x_ptr, mean_ptr, var_ptr, weight_ptr, bias_ptr, out_ptr,
    num_samples, height, width, eps,
    BLOCK_N: tl.constexpr,
):
    n = tl.program_id(0)
    total = num_samples * height * width
    # mean
    s = tl.zeros((1,), dtype=tl.float32)
    s2 = tl.zeros((1,), dtype=tl.float32)
    for start in range(0, total, BLOCK_N):
        idx = start + tl.arange(0, BLOCK_N)
        mask = idx < total
        v = tl.load(x_ptr + n * total + idx, mask=mask, other=0.0).to(tl.float32)
        s += tl.sum(v)
        s2 += tl.sum(v * v)
    mean = s / total
    var = s2 / total - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + n)
    b = tl.load(bias_ptr + n)
    # store
    for start in range(0, total, BLOCK_N):
        idx = start + tl.arange(0, BLOCK_N)
        mask = idx < total
        v = tl.load(x_ptr + n * total + idx, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * w + b
        tl.store(out_ptr + n * total + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5
        self.register_buffer('mean1', torch.zeros(num_features1))
        self.register_buffer('var1', torch.ones(num_features1))
        self.register_buffer('weight1', torch.ones(num_features1))
        self.register_buffer('bias1', torch.zeros(num_features1))
        self.register_buffer('mean2', torch.zeros(num_features2))
        self.register_buffer('var2', torch.ones(num_features2))
        self.register_buffer('weight2', torch.ones(num_features2))
        self.register_buffer('bias2', torch.zeros(num_features2))

    def forward(self, x1, x2):
        B, C1, H, W = x1.shape
        C2 = x2.shape[1]
        out = torch.empty((B, C1 + C2, H, W), device=x1.device, dtype=x1.dtype)
        _bn_kernel[(C1,)](
            x1, self.mean1, self.var1, self.weight1, self.bias1, out,
            B, H, W, self.eps, BLOCK_N=1024,
        )
        _bn_kernel[(C2,)](
            x2, self.mean2, self.var2, self.weight2, self.bias2,
            out[:, C1:], B, H, W, self.eps, BLOCK_N=1024,
        )
        return out
