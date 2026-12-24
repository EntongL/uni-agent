import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_reduce_kernel(
    x_ptr, mean_ptr, var_ptr,
    num_spatial, num_channels, batch,
    BLOCK_S: tl.constexpr,
):
    n = tl.program_id(0)
    s = tl.arange(0, BLOCK_S)
    s_mask = s < num_spatial
    base = x_ptr + n * num_spatial
    total = tl.zeros((BLOCK_S,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK_S,), dtype=tl.float32)
    for b in range(0, batch):
        x = tl.load(base + b * num_spatial + s, mask=s_mask, other=0.0).to(tl.float32)
        total += x
        total_sq += x * x
    mean = tl.sum(total) / (num_spatial * batch)
    var = tl.sum(total_sq) / (num_spatial * batch) - mean * mean
    tl.store(mean_ptr + n, mean)
    tl.store(var_ptr + n, var)


@triton.jit
def _bn_cat_kernel(
    x1_ptr, x2_ptr, m1_ptr, v1_ptr, m2_ptr, v2_ptr,
    out_ptr,
    num_spatial, n1, n2, eps,
    BLOCK_S: tl.constexpr,
):
    n = tl.program_id(0)
    spatial = tl.arange(0, BLOCK_S)
    out_base = out_ptr + n * (n1 + n2)
    if n < n1:
        mean = tl.load(m1_ptr + n)
        var = tl.load(v1_ptr + n)
        base = x1_ptr + n * num_spatial
        dst = out_base
    else:
        n2idx = n - n1
        mean = tl.load(m2_ptr + n2idx)
        var = tl.load(v2_ptr + n2idx)
        base = x2_ptr + n2idx * num_spatial
        dst = out_base + n1 * num_spatial
    inv_std = 1.0 / tl.sqrt(var + eps)
    for s0 in range(0, num_spatial, BLOCK_S):
        idx = s0 + spatial
        mask = idx < num_spatial
        x = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * inv_std
        tl.store(dst + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5

    def forward(self, x1, x2):
        n1 = self.num_features1
        n2 = self.num_features2
        batch = x1.shape[0]
        num_spatial = x1.shape[2] * x1.shape[3]
        dev = x1.device
        m1 = torch.empty(n1, device=dev, dtype=torch.float32)
        v1 = torch.empty(n1, device=dev, dtype=torch.float32)
        m2 = torch.empty(n2, device=dev, dtype=torch.float32)
        v2 = torch.empty(n2, device=dev, dtype=torch.float32)
        out = torch.empty(x1.shape[0], n1 + n2, x1.shape[2], x1.shape[3],
                          device=dev, dtype=x1.dtype)

        BLOCK_S = 1024
        _bn_reduce_kernel[(n1,)](
            x1, m1, v1, num_spatial, n1, batch, BLOCK_S=BLOCK_S,
        )
        _bn_reduce_kernel[(n2,)](
            x2, m2, v2, num_spatial, n2, batch, BLOCK_S=BLOCK_S,
        )
        _bn_cat_kernel[(n1 + n2,)](
            x1, x2, m1, v1, m2, v2,
            out,
            num_spatial, n1, n2, self.eps,
            BLOCK_S=BLOCK_S,
        )
        return out
