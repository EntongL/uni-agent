import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_add_kernel(X, Mean, Out,
                      K, K_off, K_stride, n_out,
                      BLOCK_SIZE: tl.constexpr):
    # Mean over K strided elements of the flattened input, plus scalar Mean.
    # Each program computes one output element.
    pid = tl.program_id(0)
    if pid >= n_out:
        return
    base = pid * K_off
    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    for start in range(0, K, BLOCK_SIZE):
        k = start + tl.arange(0, BLOCK_SIZE)
        mask = k < K
        ptrs = X + base + k * K_stride
        x = tl.load(ptrs, mask=mask, other=0.0)
        acc += x
    m = tl.sum(acc, axis=0) / K
    out = m + tl.load(Mean)
    tl.store(Out + pid, out)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        flat = x.reshape(-1)
        N = B * C * H * W
        mean_dim = self.mean_dim
        BLOCK_SIZE = 64
        if mean_dim == 0:
            K, K_off, K_stride, n_out = N, 0, 1, 1
        elif mean_dim == 1:
            K, K_off, K_stride, n_out = C, 0, H * W, B * H * W
        elif mean_dim == 2:
            K, K_off, K_stride, n_out = H, 0, W, B * C * W
        else:
            K, K_off, K_stride, n_out = W, 0, 1, B * C * H
        out = torch.empty((n_out,), device=x.device, dtype=x.dtype)
        grid = (n_out,)
        _mean_add_kernel[grid](flat, self.mean, out, K, K_off, K_stride, n_out,
                               BLOCK_SIZE=BLOCK_SIZE)
        return out
