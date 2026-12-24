import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_train_kernel(
    x_ptr, out_ptr, weight_ptr, bias_ptr,
    running_mean_ptr, running_var_ptr,
    in_channels, num_spatial, batch_size, eps, momentum,
    out_channels, out_offset,
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    # input element (n, c, s) is at n*in_channels*num_spatial + c*num_spatial + s
    in_row_stride = in_channels * num_spatial
    in_base = c * num_spatial

    # output element (n, out_offset+c, s) is at n*out_channels*num_spatial + (out_offset+c)*num_spatial + s
    out_row_stride = out_channels * num_spatial
    out_base = (out_offset + c) * num_spatial

    # Pass 1: sum and sum of squares over batch and spatial dims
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

    mean = total / (batch_size * num_spatial)
    var = total_sq / (batch_size * num_spatial) - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # Update running stats
    rm = tl.load(running_mean_ptr + c)
    rv = tl.load(running_var_ptr + c)
    new_rm = (1.0 - momentum) * rm + momentum * mean
    new_rv = (1.0 - momentum) * rv + momentum * var
    tl.store(running_mean_ptr + c, new_rm)
    tl.store(running_var_ptr + c, new_rv)

    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)

    # Pass 2: normalize and write to output
    for n in range(0, batch_size):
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
        self.momentum = 0.1
        self.register_buffer('w1', torch.ones(num_features1))
        self.register_buffer('b1', torch.zeros(num_features1))
        self.register_buffer('rm1', torch.zeros(num_features1))
        self.register_buffer('rv1', torch.ones(num_features1))
        self.register_buffer('w2', torch.ones(num_features2))
        self.register_buffer('b2', torch.zeros(num_features2))
        self.register_buffer('rm2', torch.zeros(num_features2))
        self.register_buffer('rv2', torch.ones(num_features2))

    def forward(self, x1, x2):
        N1, C1, H1, W1 = x1.shape
        N2, C2, H2, W2 = x2.shape
        num_spatial1 = H1 * W1
        num_spatial2 = H2 * W2
        total_channels = C1 + C2
        out = torch.empty((N1, total_channels, H1, W1), dtype=x1.dtype, device=x1.device)

        _bn_train_kernel[(C1,)](
            x1, out, self.w1, self.b1, self.rm1, self.rv1,
            C1, num_spatial1, N1, self.eps, self.momentum,
            total_channels, 0,
            BLOCK=1024,
        )
        _bn_train_kernel[(C2,)](
            x2, out, self.w2, self.b2, self.rm2, self.rv2,
            C2, num_spatial2, N2, self.eps, self.momentum,
            total_channels, C1,
            BLOCK=1024,
        )
        return out
