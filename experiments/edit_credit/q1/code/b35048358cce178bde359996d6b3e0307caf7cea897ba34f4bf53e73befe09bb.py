import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_train_kernel(
    x_ptr, out_ptr, weight_ptr, bias_ptr,
    num_samples, hw, eps,
    BLOCK_N: tl.constexpr,
):
    n = tl.program_id(0)
    total = num_samples * hw
    # two-pass: compute mean first, then variance (stable, matches torch)
    s = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for start in range(0, total, BLOCK_N):
        idx = start + tl.arange(0, BLOCK_N)
        mask = idx < total
        v = tl.load(x_ptr + n * total + idx, mask=mask, other=0.0).to(tl.float32)
        s += v
    mean = tl.sum(s) / total
    d = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for start in range(0, total, BLOCK_N):
        idx = start + tl.arange(0, BLOCK_N)
        mask = idx < total
        v = tl.load(x_ptr + n * total + idx, mask=mask, other=0.0).to(tl.float32)
        dd = v - mean
        d += dd * dd
    var = tl.sum(d) / total
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + n)
    b = tl.load(bias_ptr + n)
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
        self.register_buffer('weight1', torch.ones(num_features1))
        self.register_buffer('bias1', torch.zeros(num_features1))
        self.register_buffer('weight2', torch.ones(num_features2))
        self.register_buffer('bias2', torch.zeros(num_features2))

    def forward(self, x1, x2):
        B, C1, H, W = x1.shape
        C2 = x2.shape[1]
        hw = H * W
        out = torch.empty((B, C1 + C2, H, W), device=x1.device, dtype=x1.dtype)
        tmp1 = torch.empty((B, C1, H, W), device=x1.device, dtype=x1.dtype)
        tmp2 = torch.empty((B, C2, H, W), device=x1.device, dtype=x1.dtype)
        _bn_train_kernel[(C1,)](
            x1, tmp1, self.weight1, self.bias1, B, hw, self.eps, BLOCK_N=1024,
        )
        _bn_train_kernel[(C2,)](
            x2, tmp2, self.weight2, self.bias2, B, hw, self.eps, BLOCK_N=1024,
        )
        out[:, :C1] = tmp1
        out[:, C1:] = tmp2
        return out
