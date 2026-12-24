import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_relu_partial_kernel(x_ptr, part_ptr, M, N,
                            NUM_PROGRAMS: tl.constexpr, BLOCK: tl.constexpr):
    # Each program handles a strided set of rows; loops over column tiles.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for row in range(pid, N, nprog):
        base = x_ptr + row * M
        for c0 in range(0, M, BLOCK):
            offs = c0 + tl.arange(0, BLOCK)
            mask = offs < M
            x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
            y = tl.maximum(x, 0.0)  # relu(x)
            # F.kl_div(input=x, target=y) = y * log(y / x) - y + x
            y_safe = tl.where(y > 0.0, y, 1.0)
            x_safe = tl.where(x > 0.0, x, 1.0)
            val = y * tl.log(y_safe / x_safe) - y + x
            val = tl.where(mask, val, 0.0)
            acc += val
    part_ptr = part_ptr + pid * M
    offs = tl.arange(0, BLOCK)
    tl.store(part_ptr + offs, acc, mask=offs < M)


@triton.jit
def _mean_bias_kernel(part_ptr, bias_ptr, out_ptr, M, N,
                      NUM_PROGRAMS: tl.constexpr, BLOCK: tl.constexpr):
    # Each program handles one output column, summing across all programs.
    col = tl.program_id(0)
    acc = tl.zeros((), dtype=tl.float32)
    for p in range(0, NUM_PROGRAMS):
        v = tl.load(part_ptr + p * M + col)
        acc += v
    b = tl.load(bias_ptr + col)
    out = acc / N + b
    tl.store(out_ptr + col, out.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, reduction_ratio, in_features, bias_shape):
        super().__init__()
        self.reduction_ratio = reduction_ratio
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N = x.shape[0]
        M = x.shape[1]
        NUM_PROGRAMS = 256
        BLOCK = triton.next_power_of_2(M)
        part = torch.empty((NUM_PROGRAMS, M), device=x.device, dtype=x.dtype)
        _kl_relu_partial_kernel[(NUM_PROGRAMS,)](
            x, part, M, N, NUM_PROGRAMS, BLOCK=BLOCK, num_warps=4)
        out = torch.empty(M, device=x.device, dtype=x.dtype)
        _mean_bias_kernel[(M,)](part, self.bias, out, M, N,
                                NUM_PROGRAMS, BLOCK=BLOCK, num_warps=1)
        return out
