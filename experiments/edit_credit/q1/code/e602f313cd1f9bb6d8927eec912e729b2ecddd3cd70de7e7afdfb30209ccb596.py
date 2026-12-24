import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_kernel(
    x1_ptr, x2_ptr, out_ptr,
    num_spatial, n1, n2,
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
    for s0 in range(0, num_spatial, BLOCK_S):
        idx = s0 + s
        mask = idx < num_spatial
        x = tl.load(base + idx, mask=mask, other=0.0)
        tl.store(dst + idx, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2

    def forward(self, x1, x2):
        n1 = self.num_features1
        n2 = self.num_features2
        num_spatial = x1.shape[2] * x1.shape[3]
        out = torch.empty(x1.shape[0], n1 + n2, x1.shape[2], x1.shape[3],
                          device=x1.device, dtype=x1.dtype)
        BLOCK_S = 1024
        _cat_kernel[(n1 + n2,)](
            x1, x2, out,
            num_spatial, n1, n2,
            BLOCK_S=BLOCK_S,
        )
        return out
