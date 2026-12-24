import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_kernel(
    x_ptr, out_ptr, w_ptr, b_ptr,
    in_channels, num_spatial, batch_size, eps,
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    in_row_stride = in_channels * num_spatial
    in_base = c * num_spatial
    out_base = c * num_spatial

    # Pass 1: reduce over batch and spatial dims for this channel
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for n in range(0, batch_size):
        row = n * in_row_stride + in_base
        for start in range(0, num_spatial, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < num_spatial
            v = tl.load(x_ptr + row + offs, mask=mask, other=0.0).to(tl.float32)
            total += tl.sum(v)
            total_sq += tl.sum(v * v)

    count = batch_size * num_spatial
    mean = total / count
    var = total_sq / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(w_ptr + c)
    b = tl.load(b_ptr + c)

    # Pass 2: normalize and write to output
    for n in range(0, batch_size):
        in_row = n * in_row_stride + in_base
        out_row = n * in_row_stride + out_base
        for start in range(0, num_spatial, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < num_spatial
            v = tl.load(x_ptr + in_row + offs, mask=mask, other=0.0).to(tl.float32)
            y = (v - mean) * rstd * w + b
            tl.store(out_ptr + out_row + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5
        self.register_buffer('w1', torch.ones(num_features1))
        self.register_buffer('b1', torch.zeros(num_features1))
        self.register_buffer('w2', torch.ones(num_features2))
        self.register_buffer('b2', torch.zeros(num_features2))

    def forward(self, x1, x2):
        N1, C1, H1, W1 = x1.shape
        C2 = x2.shape[1]
        total_channels = C1 + C2
        num_spatial = H1 * W1
        # Unify the two inputs into a single contiguous [N, C1+C2, S] tensor so
        # the kernel can treat every channel uniformly (no per-program pointer select).
        x = torch.cat([x1, x2], dim=1).contiguous()
        weight = torch.cat([self.w1, self.w2], dim=0)
        bias = torch.cat([self.b1, self.b2], dim=0)
        out = torch.empty((N1, total_channels, H1, W1), dtype=x1.dtype, device=x1.device)

        _bn_cat_kernel[(total_channels,)](
            x, out, weight, bias,
            total_channels, num_spatial, N1, self.eps,
            BLOCK=1024,
        )
        return out
