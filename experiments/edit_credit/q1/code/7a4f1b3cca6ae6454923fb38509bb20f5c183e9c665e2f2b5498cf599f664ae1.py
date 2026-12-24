import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_fused_kernel(
    x1_ptr, x2_ptr,
    out_ptr,
    num_spatial, n1, n2, batch, eps,
    BLOCK_S: tl.constexpr,
):
    n = tl.program_id(0)
    if n < n1:
        base = x1_ptr + n * num_spatial
        dst = out_ptr + n * (n1 + n2)
    else:
        n2idx = n - n1
        base = x2_ptr + n2idx * num_spatial
        dst = out_ptr + n * (n1 + n2) + n1 * num_spatial

    s = tl.arange(0, BLOCK_S)
    s_mask = s < num_spatial
    total = tl.zeros((BLOCK_S,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK_S,), dtype=tl.float32)
    for b in range(0, batch):
        x = tl.load(base + b * num_spatial + s, mask=s_mask, other=0.0).to(tl.float32)
        total += x
        total_sq += x * x
    mean = tl.sum(total) / (num_spatial * batch)
    var = tl.sum(total_sq) / (num_spatial * batch) - mean * mean
    inv_std = 1.0 / tl.sqrt(var + eps)

    for s0 in range(0, num_spatial, BLOCK_S):
        idx = s0 + s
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
        out = torch.empty(x1.shape[0], n1 + n2, x1.shape[2], x1.shape[3],
                          device=x1.device, dtype=x1.dtype)
        BLOCK_S = 1024
        _bn_cat_fused_kernel[(n1 + n2,)](
            x1, x2, out,
            num_spatial, n1, n2, batch, self.eps,
            BLOCK_S=BLOCK_S,
        )
        return out
