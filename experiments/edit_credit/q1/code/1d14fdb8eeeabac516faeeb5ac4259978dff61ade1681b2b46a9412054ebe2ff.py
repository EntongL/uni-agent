import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_train_channel_kernel(
    x_ptr, out_ptr, weight1_ptr, bias1_ptr, weight2_ptr, bias2_ptr,
    c1, total_channels, num_spatial, batch_size, eps,
    BLOCK: tl.constexpr,
):
    # x is the concatenated (N, total_channels, H, W) tensor; each program handles one channel.
    c = tl.program_id(0)
    in_row_stride = total_channels * num_spatial
    in_base = c * num_spatial

    # select weight/bias based on which input this channel belongs to
    if c < c1:
        w = tl.load(weight1_ptr + c)
        b = tl.load(bias1_ptr + c)
    else:
        w = tl.load(weight2_ptr + (c - c1))
        b = tl.load(bias2_ptr + (c - c1))

    # Pass 1: compute batch stats for this channel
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

    # Pass 2: normalize and write
    for n in range(0, batch_size):
        in_row = n * in_row_stride + in_base
        out_row = n * in_row_stride + in_base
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
        N2, C2, H2, W2 = x2.shape
        num_spatial = H1 * W1
        total_channels = C1 + C2
        # Stage the concatenation (data movement only); BN math stays in Triton.
        xcat = torch.cat([x1, x2], dim=1)
        out = torch.empty_like(xcat)

        _bn_train_channel_kernel[(total_channels,)](
            xcat, out, self.w1, self.b1, self.w2, self.b2,
            C1, total_channels, num_spatial, N1, self.eps,
            BLOCK=1024,
        )
        return out
