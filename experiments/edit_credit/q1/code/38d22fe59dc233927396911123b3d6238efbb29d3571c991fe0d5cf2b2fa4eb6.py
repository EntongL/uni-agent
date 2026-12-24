import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_apply_cat_kernel(
    x1_ptr, x2_ptr, out_ptr,
    mean1_ptr, var1_ptr, mean2_ptr, var2_ptr,
    w1_ptr, b1_ptr, w2_ptr, b2_ptr,
    num_spatial, n1, n2,
    eps,
    BLOCK_S: tl.constexpr,
):
    n = tl.program_id(0)
    if n < n1:
        base = x1_ptr + n * num_spatial
        dst = out_ptr + n * num_spatial
        mean = tl.load(mean1_ptr + n)
        var = tl.load(var1_ptr + n)
        w = tl.load(w1_ptr + n)
        b = tl.load(b1_ptr + n)
    else:
        n2idx = n - n1
        base = x2_ptr + n2idx * num_spatial
        dst = out_ptr + (n1 + n2idx) * num_spatial
        mean = tl.load(mean2_ptr + n2idx)
        var = tl.load(var2_ptr + n2idx)
        w = tl.load(w2_ptr + n2idx)
        b = tl.load(b2_ptr + n2idx)
    rstd = tl.rsqrt(var + eps)
    s = tl.arange(0, BLOCK_S)
    for s0 in range(0, num_spatial, BLOCK_S):
        idx = s0 + s
        mask = idx < num_spatial
        x = tl.load(base + idx, mask=mask, other=0.0)
        y = (x - mean) * rstd * w + b
        tl.store(dst + idx, y, mask=mask)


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
        dev = x1.device
        eps = 1e-5

        bn1 = self.bn1
        bn2 = self.bn2

        # Reference runs in training mode (nn.Module default), so BatchNorm2d
        # uses batch statistics computed over (N, H, W) for each channel.
        x1f = x1.to(torch.float64)
        x2f = x2.to(torch.float64)
        mean1 = x1f.mean(dim=(0, 2, 3))
        var1 = x1f.var(dim=(0, 2, 3), unbiased=False)
        mean2 = x2f.mean(dim=(0, 2, 3))
        var2 = x2f.var(dim=(0, 2, 3), unbiased=False)

        w1 = bn1.weight.to(torch.float64)
        b1 = bn1.bias.to(torch.float64)
        w2 = bn2.weight.to(torch.float64)
        b2 = bn2.bias.to(torch.float64)

        out = torch.empty(x1.shape[0], n1 + n2, H, W,
                          device=dev, dtype=x1.dtype)

        _bn_apply_cat_kernel[(n1 + n2,)](
            x1, x2, out,
            mean1, var1, mean2, var2,
            w1, b1, w2, b2,
            num_spatial, n1, n2,
            eps,
            BLOCK_S=1024,
        )
        return out
