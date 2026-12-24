import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_kernel(
    a_ptr, b_ptr, out_ptr,
    num_spatial, n1, n2,
    BLOCK_S: tl.constexpr,
):
    n = tl.program_id(0)
    if n < n1:
        base = a_ptr + n * num_spatial
        dst = out_ptr + n * num_spatial
    else:
        n2idx = n - n1
        base = b_ptr + n2idx * num_spatial
        dst = out_ptr + (n1 + n2idx) * num_spatial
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
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)

    def forward(self, x1, x2):
        n1 = self.num_features1
        n2 = self.num_features2
        H, W = x1.shape[2], x1.shape[3]
        num_spatial = H * W

        y1 = self.bn1(x1)
        y2 = self.bn2(x2)

        out = torch.empty(x1.shape[0], n1 + n2, H, W,
                          device=x1.device, dtype=x1.dtype)
        _cat_kernel[(n1 + n2,)](
            y1, y2, out,
            num_spatial, n1, n2,
            BLOCK_S=1024,
        )
        return out
