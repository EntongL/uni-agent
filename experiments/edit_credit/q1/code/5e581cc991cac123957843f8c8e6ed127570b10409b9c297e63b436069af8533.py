import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(
    x_ptr, mean_ptr, rstd_ptr,
    in_channels, num_spatial, batch_size, eps,
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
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
    tl.store(mean_ptr + c, mean)
    tl.store(rstd_ptr + c, rstd)


@triton.jit
def _bn_apply_kernel(
    x_ptr, out_ptr, weight_ptr, bias_ptr, mean_ptr, rstd_ptr,
    in_channels, out_channels, out_offset, num_spatial, batch_size,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    c = tl.program_id(1)
    in_row_stride = in_channels * num_spatial
    in_base = c * num_spatial
    out_row_stride = out_channels * num_spatial
    out_base = (out_offset + c) * num_spatial

    mean = tl.load(mean_ptr + c)
    rstd = tl.load(rstd_ptr + c)
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)

    n = pid
    in_row = n * in_row_stride + in_base
    out_row = n * out_row_stride + out_base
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

        mean1 = torch.empty(C1, dtype=torch.float32, device=x1.device)
        rstd1 = torch.empty(C1, dtype=torch.float32, device=x1.device)
        mean2 = torch.empty(C2, dtype=torch.float32, device=x1.device)
        rstd2 = torch.empty(C2, dtype=torch.float32, device=x1.device)

        _bn_stats_kernel[(C1,)](
            x1, mean1, rstd1, C1, num_spatial1, N1, self.eps, BLOCK=1024,
        )
        _bn_stats_kernel[(C2,)](
            x2, mean2, rstd2, C2, num_spatial2, N2, self.eps, BLOCK=1024,
        )

        _bn_apply_kernel[(N1, C1)](
            x1, out, self.w1, self.b1, mean1, rstd1,
            C1, total_channels, 0, num_spatial1, N1, BLOCK=1024,
        )
        _bn_apply_kernel[(N2, C2)](
            x2, out, self.w2, self.b2, mean2, rstd2,
            C2, total_channels, C1, num_spatial2, N2, BLOCK=1024,
        )
        return out
