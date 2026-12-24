import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_add_kernel(X, Mean, Out,
                      B, C, H, W,
                      mean_dim,
                      BLOCK_SIZE: tl.constexpr):
    # X is the flattened (B, C, H, W) tensor.
    # We compute the mean over the chosen flattened dimension and add the
    # scalar Mean parameter.
    #
    # For mean_dim == 1 (the reference case): mean over C.
    #   Output shape (B, H, W);  out[b,h,w] = mean over c + mean
    pid = tl.program_id(0)
    total = B * H * W
    if pid >= total:
        return
    b = pid // (H * W)
    rem = pid % (H * W)
    h = rem // W
    w = rem % W

    c = tl.arange(0, BLOCK_SIZE)
    mask = c < C
    ptrs = X + (b * C + c) * (H * W) + (h * W + w)
    x = tl.load(ptrs, mask=mask, other=0.0)
    m = tl.sum(x, axis=0) / C
    out = m + tl.load(Mean)
    tl.store(Out + (b * H + h) * W + w, out)


@triton.jit
def _mean_add_generic(X, Mean, Out,
                      mean_dim, n_out, N, K, K_off, K_stride,
                      BLOCK_SIZE: tl.constexpr):
    # Generic mean over flattened dim mean_dim.
    # out = mean over K elements of X (strided) + Mean
    pid = tl.program_id(0)
    if pid >= n_out:
        return
    base = pid * K_off
    acc = 0.0
    for start in range(0, K, BLOCK_SIZE):
        k = start + tl.arange(0, BLOCK_SIZE)
        mask = k < K
        ptrs = X + base + k * K_stride
        x = tl.load(ptrs, mask=mask, other=0.0)
        acc += tl.sum(x, axis=0)
    m = acc / K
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
        mean_dim = self.mean_dim
        BLOCK_SIZE = 64
        if mean_dim == 1:
            # mean over C -> output (B, H, W)
            n_out = B * H * W
            out = torch.empty((B, H, W), device=x.device, dtype=x.dtype)
            grid = (n_out,)
            _mean_add_kernel[grid](x, self.mean, out, B, C, H, W, mean_dim,
                                   BLOCK_SIZE=BLOCK_SIZE)
            return out
        else:
            # generic path: mean over flattened dim mean_dim
            flat = x.reshape(-1)
            N = B * C * H * W
            if mean_dim == 0:
                K, K_off, K_stride, n_out = N, 0, 1, 1
            elif mean_dim == 2:
                K, K_off, K_stride, n_out = H, 0, 1, B * C * W
            elif mean_dim == 3:
                K, K_off, K_stride, n_out = W, 0, 1, B * C * H
            else:
                return torch.mean(flat, dim=mean_dim) + self.mean
            out = torch.empty((n_out,), device=x.device, dtype=x.dtype)
            grid = (n_out,)
            _mean_add_generic[grid](flat, self.mean, out, mean_dim, n_out,
                                    N, K, K_off, K_stride,
                                    BLOCK_SIZE=BLOCK_SIZE)
            return out
