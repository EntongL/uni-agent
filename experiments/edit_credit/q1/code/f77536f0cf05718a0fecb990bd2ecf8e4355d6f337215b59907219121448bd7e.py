import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    in_dim,
    out_dim,
    BLOCK_IN: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    # Each program computes one output row (a 1D linear: in_dim -> out_dim).
    pid = tl.program_id(0)
    offs_in = tl.arange(0, BLOCK_IN)
    offs_out = tl.arange(0, BLOCK_OUT)
    mask_in = offs_in < in_dim
    x = tl.load(x_ptr + pid * in_dim + offs_in, mask=mask_in, other=0.0)
    acc = tl.zeros((BLOCK_OUT,), dtype=x.dtype)
    for i in range(0, in_dim, BLOCK_IN):
        i_offs = i + offs_in
        x_t = tl.load(x_ptr + pid * in_dim + i_offs, mask=i_offs < in_dim, other=0.0)
        # w is [out_dim, in_dim]; load column-major slice w[offs_out, i_offs]
        w_t = tl.load(w_ptr + offs_out[:, None] * in_dim + i_offs[None, :],
                      mask=(i_offs[None, :] < in_dim), other=0.0)
        acc += tl.sum(w_t * x_t[None, :], axis=1)
    bias = tl.load(b_ptr + offs_out)
    res = acc + bias
    tl.store(out_ptr + pid * out_dim + offs_out, res)


@triton.jit
def _tanh_kernel(
    x_ptr,
    out_ptr,
    total,
    BLOCK: tl.constexpr,
):
    base = tl.program_id(0) * BLOCK
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    for start in range(base, total, step):
        n = start + tl.arange(0, BLOCK)
        mask = n < total
        v = tl.load(x_ptr + n, mask=mask, other=0.0)
        out = tl.exp(2.0 * v)
        out = (out - 1.0) / (out + 1.0)
        tl.store(out_ptr + n, out, mask=mask)


@triton.jit
def _logical_and_kernel(
    x_ptr,
    out_ptr,
    total,
    BLOCK: tl.constexpr,
):
    base = tl.program_id(0) * BLOCK
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    for start in range(base, total, step):
        n = start + tl.arange(0, BLOCK)
        mask = n < total
        v = tl.load(x_ptr + n, mask=mask, other=0.0)
        out = tl.where((v > 0) & (v < 1), 1, 0)
        tl.store(out_ptr + n, out.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size: int, intermediate_size: int):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.intermediate_size = intermediate_size
        self.fc1 = nn.Linear(input_size, intermediate_size)
        self.tanh = nn.Tanh()
        self.fc2 = nn.Linear(intermediate_size, input_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # fc1: x [N, in] -> h [N, mid]
        w1 = self.fc1.weight  # [mid, in]
        b1 = self.fc1.bias    # [mid]
        w2 = self.fc2.weight  # [in, mid]
        b2 = self.fc2.bias    # [in]

        N = x.shape[0]
        in_dim = self.input_size
        mid_dim = self.intermediate_size

        h = torch.empty((N, mid_dim), dtype=x.dtype, device=x.device)
        _linear_kernel[(N,)](x, w1, b1, h, in_dim, mid_dim,
                             BLOCK_IN=128, BLOCK_OUT=64)

        h_t = torch.empty((N, mid_dim), dtype=x.dtype, device=x.device)
        total_h = N * mid_dim
        _tanh_kernel[(256,)](h, h_t, total_h, BLOCK=1024)

        y = torch.empty((N, in_dim), dtype=x.dtype, device=x.device)
        _linear_kernel[(N,)](h_t, w2, b2, y, mid_dim, in_dim,
                             BLOCK_IN=64, BLOCK_OUT=128)

        out = torch.empty((N, in_dim), dtype=torch.bool, device=x.device)
        total_y = N * in_dim
        _logical_and_kernel[(256,)](y, out, total_y, BLOCK=1024)

        return out
