import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(
    x1_ptr, x2_ptr, mean_ptr, rstd_ptr,
    c1, c2, num_spatial1, num_spatial2, batch_size, eps,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < c1:
        c = pid
        x_ptr = x1_ptr
        in_channels = c1
        num_spatial = num_spatial1
    else:
        c = pid - c1
        x_ptr = x2_ptr
        in_channels = c2
        num_spatial = num_spatial2

    in_row_stride = in_channels * num_spatial
    in_base = c * num_spatial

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
    tl.store(mean_ptr + pid, mean)
    tl.store(rstd_ptr + pid, rstd)


@triton.jit
def _bn_apply_kernel(
    x1_ptr, x2_ptr, out_ptr,
    w1_ptr, b1_ptr, w2_ptr, b2_ptr, mean_ptr, rstd_ptr,
    c1, c2, num_spatial1, num_spatial2, batch_size, total_channels,
    BLOCK: tl.constexpr,
):
    n = tl.program_id(0)
    pid = tl.program_id(1)
    if pid < c1:
        c = pid
        x_ptr = x1_ptr
        w_ptr = w1_ptr
        b_ptr = b1_ptr
        in_channels = c1
        num_spatial = num_spatial1
        out_offset = 0
    else:
        c = pid - c1
        x_ptr = x2_ptr
        w_ptr = w2_ptr
        b_ptr = b2_ptr
        in_channels = c2
        num_spatial = num_spatial2
        out_offset = c1

    mean = tl.load(mean_ptr + pid)
    rstd = tl.load(rstd_ptr + pid)
    w = tl.load(w_ptr + c)
    b = tl.load(b_ptr + c)

    in_row = n * (in_channels * num_spatial) + c * num_spatial
    out_row = n * (total_channels * num_spatial) + (out_offset + c) * num_spatial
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
        num_spatial1 = H1 * W1
        num_spatial2 = H2 * W2
        total_channels = C1 + C2
        out = torch.empty((N1, total_channels, H1, W1), dtype=x1.dtype, device=x1.device)

        mean = torch.empty(total_channels, dtype=torch.float32, device=x1.device)
        rstd = torch.empty(total_channels, dtype=torch.float32, device=x1.device)

        _bn_stats_kernel[(total_channels,)](
            x1, x2, mean, rstd,
            C1, C2, num_spatial1, num_spatial2, N1, self.eps,
            BLOCK=1024,
        )
        _bn_apply_kernel[(N1, total_channels)](
            x1, x2, out,
            self.w1, self.b1, self.w2, self.b2, mean, rstd,
            C1, C2, num_spatial1, num_spatial2, N1, total_channels,
            BLOCK=1024,
        )
        return out
