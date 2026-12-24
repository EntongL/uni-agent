import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_normalize_kernel(
    x_ptr, weight_ptr, bias_ptr, mean_ptr, var_ptr, out_ptr,
    num_spatial, num_features, eps,
    BLOCK_N: tl.constexpr, BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid
    spatial = tl.arange(0, BLOCK_S)
    s_mask = spatial < num_spatial
    mean = tl.load(mean_ptr + n)
    var = tl.load(var_ptr + n)
    w = tl.load(weight_ptr + n)
    b = tl.load(bias_ptr + n)
    inv_std = 1.0 / tl.sqrt(var + eps)
    base = x_ptr + n * num_spatial
    for s0 in range(0, num_spatial, BLOCK_S):
        idx = s0 + spatial
        mask = idx < num_spatial
        x = tl.load(base + idx, mask=mask, other=0.0)
        y = (x - mean) * inv_std * w + b
        tl.store(out_ptr + n * num_spatial + idx, y, mask=mask)


@triton.jit
def _bn_cat_kernel(
    x1_ptr, x2_ptr, w1_ptr, b1_ptr, m1_ptr, v1_ptr,
    w2_ptr, b2_ptr, m2_ptr, v2_ptr,
    out_ptr,
    num_spatial, n1, n2, eps,
    BLOCK_N: tl.constexpr, BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid
    spatial = tl.arange(0, BLOCK_S)
    s_mask = spatial < num_spatial
    out_base = out_ptr + n * (n1 + n2)
    if n < n1:
        mean = tl.load(m1_ptr + n)
        var = tl.load(v1_ptr + n)
        w = tl.load(w1_ptr + n)
        b = tl.load(b1_ptr + n)
        inv_std = 1.0 / tl.sqrt(var + eps)
        base = x1_ptr + n * num_spatial
        for s0 in range(0, num_spatial, BLOCK_S):
            idx = s0 + spatial
            mask = idx < num_spatial
            x = tl.load(base + idx, mask=mask, other=0.0)
            y = (x - mean) * inv_std * w + b
            tl.store(out_base + idx, y, mask=mask)
    else:
        n2idx = n - n1
        mean = tl.load(m2_ptr + n2idx)
        var = tl.load(v2_ptr + n2idx)
        w = tl.load(w2_ptr + n2idx)
        b = tl.load(b2_ptr + n2idx)
        inv_std = 1.0 / tl.sqrt(var + eps)
        base = x2_ptr + n2idx * num_spatial
        for s0 in range(0, num_spatial, BLOCK_S):
            idx = s0 + spatial
            mask = idx < num_spatial
            x = tl.load(base + idx, mask=mask, other=0.0)
            y = (x - mean) * inv_std * w + b
            tl.store(out_base + n1 * num_spatial + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5
        self.momentum = 0.1
        self.weight1 = torch.ones(num_features1)
        self.bias1 = torch.zeros(num_features1)
        self.running_mean1 = torch.zeros(num_features1)
        self.running_var1 = torch.ones(num_features1)
        self.weight2 = torch.ones(num_features2)
        self.bias2 = torch.zeros(num_features2)
        self.running_mean2 = torch.zeros(num_features2)
        self.running_var2 = torch.ones(num_features2)

    def _stats(self, x, num_features):
        spatial = x.shape[2] * x.shape[3]
        x2d = x.reshape(num_features, -1)
        mean = x2d.mean(dim=1)
        var = x2d.var(dim=1, unbiased=False)
        return mean, var

    def forward(self, x1, x2):
        n1 = self.num_features1
        n2 = self.num_features2
        num_spatial = x1.shape[2] * x1.shape[3]
        out = torch.empty(x1.shape[0], n1 + n2, x1.shape[2], x1.shape[3],
                          device=x1.device, dtype=x1.dtype)

        BLOCK_S = 1024
        grid = (n1 + n2,)
        _bn_cat_kernel[grid](
            x1, x2,
            self.weight1, self.bias1, self.running_mean1, self.running_var1,
            self.weight2, self.bias2, self.running_mean2, self.running_var2,
            out,
            num_spatial, n1, n2, self.eps,
            BLOCK_N=1, BLOCK_S=BLOCK_S,
        )
        return out
