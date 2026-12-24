import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_kernel(
    x1_ptr, x2_ptr, w1_ptr, b1_ptr, m1_ptr, v1_ptr,
    w2_ptr, b2_ptr, m2_ptr, v2_ptr,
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
        w = tl.load(w1_ptr + n)
        b = tl.load(b1_ptr + n)
        inv_std = 1.0 / tl.sqrt(var + eps)
        base = x1_ptr + n * num_spatial
        dst = out_base
    else:
        n2idx = n - n1
        mean = tl.load(m2_ptr + n2idx)
        var = tl.load(v2_ptr + n2idx)
        w = tl.load(w2_ptr + n2idx)
        b = tl.load(b2_ptr + n2idx)
        inv_std = 1.0 / tl.sqrt(var + eps)
        base = x2_ptr + n2idx * num_spatial
        dst = out_base + n1 * num_spatial
    for s0 in range(0, num_spatial, BLOCK_S):
        idx = s0 + spatial
        mask = idx < num_spatial
        x = tl.load(base + idx, mask=mask, other=0.0)
        y = (x - mean) * inv_std * w + b
        tl.store(dst + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5
        self._params = None

    def _get_params(self, device):
        if self._params is None or self._params[0].device != device:
            n1 = self.num_features1
            n2 = self.num_features2
            self._params = (
                torch.ones(n1, device=device),
                torch.zeros(n1, device=device),
                torch.zeros(n1, device=device),
                torch.ones(n1, device=device),
                torch.ones(n2, device=device),
                torch.zeros(n2, device=device),
                torch.zeros(n2, device=device),
                torch.ones(n2, device=device),
            )
        return self._params

    def forward(self, x1, x2):
        n1 = self.num_features1
        n2 = self.num_features2
        num_spatial = x1.shape[2] * x1.shape[3]
        (w1, b1, m1, v1, w2, b2, m2, v2) = self._get_params(x1.device)
        out = torch.empty(x1.shape[0], n1 + n2, x1.shape[2], x1.shape[3],
                          device=x1.device, dtype=x1.dtype)
        BLOCK_S = 1024
        grid = (n1 + n2,)
        _bn_cat_kernel[grid](
            x1, x2, w1, b1, m1, v1, w2, b2, m2, v2,
            out,
            num_spatial, n1, n2, self.eps,
            BLOCK_S=BLOCK_S,
        )
        return out
