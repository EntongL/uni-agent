import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(x_ptr, mean_ptr, out_ptr, B, C, H, W, mean_dim):
    # x shape: (B, C, H, W); flattened to (B, C, H*W)
    # mean over mean_dim (a dim of the flattened 3D tensor)
    # flattened dims: 0=B, 1=C, 2=H*W
    n_flat = C * H * W  # size of dim 2
    # output shape depends on mean_dim:
    #   mean_dim == 0 -> (C, H*W)
    #   mean_dim == 1 -> (B, H*W)
    #   mean_dim == 2 -> (B, C)
    b = tl.program_id(0)
    if mean_dim == 0:
        # out[c, k] = (1/B) * sum_b x[b, c, k]
        # each program handles one (c, k)
        idx = tl.program_id(1)
        c = idx // n_flat
        k = idx % n_flat
        acc = tl.zeros((), dtype=x_ptr.dtype.element_ty)
        for bi in range(B):
            acc += tl.load(x_ptr + (bi * C + c) * H * W + k)
        val = acc / B
        tl.store(out_ptr + c * n_flat + k, val + tl.load(mean_ptr))
    elif mean_dim == 1:
        # out[b, k] = (1/C) * sum_c x[b, c, k]
        idx = tl.program_id(1)
        k = idx % n_flat
        acc = tl.zeros((), dtype=x_ptr.dtype.element_ty)
        for ci in range(C):
            acc += tl.load(x_ptr + (b * C + ci) * H * W + k)
        val = acc / C
        tl.store(out_ptr + b * n_flat + k, val + tl.load(mean_ptr))
    else:
        # mean_dim == 2: out[b, c] = (1/(H*W)) * sum_k x[b, c, k]
        c = tl.program_id(1)
        base = (b * C + c) * H * W
        acc = tl.zeros((), dtype=x_ptr.dtype.element_ty)
        for k0 in range(0, H * W, 256):
            offs = k0 + tl.arange(0, 256)
            mask = offs < H * W
            acc += tl.sum(tl.load(x_ptr + base + offs, mask=mask, other=0.0))
        val = acc / (H * W)
        tl.store(out_ptr + b * C + c, val + tl.load(mean_ptr))


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        n_flat = C * H * W
        if self.mean_dim == 0:
            out = torch.empty((C, n_flat), dtype=x.dtype, device=x.device)
            grid = (1, C * n_flat)
        elif self.mean_dim == 1:
            out = torch.empty((B, n_flat), dtype=x.dtype, device=x.device)
            grid = (B, n_flat)
        else:
            out = torch.empty((B, C), dtype=x.dtype, device=x.device)
            grid = (B, C)
        _flatten_mean_kernel[grid](
            x, self.mean, out, B, C, H, W, self.mean_dim
        )
        return out
