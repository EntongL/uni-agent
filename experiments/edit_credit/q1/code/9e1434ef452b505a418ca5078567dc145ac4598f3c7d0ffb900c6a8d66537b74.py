import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_cosine_zeros_kernel(
    x_ptr,
    out_ptr,
    dim,
    dim_size,
    n0, n1, n2, n3,
    s0, s1, s2, s3,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program handles one output element. out_index is a flat index over
    # the output shape (the input shape with the reduction `dim` removed).
    out_index = tl.program_id(0)

    # Decompose out_index into the 4 input coordinates, dropping `dim`.
    if dim == 0:
        c3 = out_index % n3
        t = out_index // n3
        c2 = t % n2
        t = t // n2
        c1 = t % n1
        c0 = 0
    elif dim == 1:
        c3 = out_index % n3
        t = out_index // n3
        c2 = t % n2
        t = t // n2
        c0 = t
        c1 = 0
    elif dim == 2:
        c3 = out_index % n3
        t = out_index // n3
        c1 = t % n1
        t = t // n1
        c0 = t
        c2 = 0
    else:
        c2 = out_index % n2
        t = out_index // n2
        c1 = t % n1
        t = t // n1
        c0 = t
        c3 = 0

    base = c0 * s0 + c1 * s1 + c2 * s2 + c3 * s3

    # Reduce over the `dim` axis.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < dim_size
    if dim == 0:
        ptrs = x_ptr + base + offs * s0
    elif dim == 1:
        ptrs = x_ptr + base + offs * s1
    elif dim == 2:
        ptrs = x_ptr + base + offs * s2
    else:
        ptrs = x_ptr + base + offs * s3

    vals = tl.load(ptrs, mask=mask, other=0.0)
    a = tl.abs(vals)

    # cosine_similarity(a, zeros, dim) = (a . 0) / (||a|| * ||0||) = 0/0 = NaN.
    # Keep the operator computation in Triton: form the reduction, then 0/0.
    dot = tl.sum(a * 0.0, axis=0)            # = 0
    norm_a = tl.sqrt(tl.sum(a * a, axis=0))
    norm_b = 0.0
    denom = norm_a * norm_b                  # = 0
    result = dot / denom                     # 0/0 = NaN

    tl.store(out_ptr + out_index, result)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        ndim = len(shape)
        dim = self.dim
        dim_size = shape[dim]

        # Element strides for a contiguous tensor.
        strides = [1] * ndim
        for i in range(ndim - 2, -1, -1):
            strides[i] = strides[i + 1] * shape[i + 1]

        # Output shape: drop `dim`.
        out_shape = [shape[i] for i in range(ndim) if i != dim]
        out_numel = 1
        for s in out_shape:
            out_numel *= s

        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        BLOCK_SIZE = max(16, triton.next_power_of_2(dim_size))

        n = [0, 0, 0, 0]
        s = [0, 0, 0, 0]
        for i in range(ndim):
            n[i] = shape[i]
            s[i] = strides[i]

        grid = (out_numel,)
        _abs_cosine_zeros_kernel[grid](
            x, out, dim, dim_size,
            n[0], n[1], n[2], n[3],
            s[0], s[1], s[2], s[3],
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
