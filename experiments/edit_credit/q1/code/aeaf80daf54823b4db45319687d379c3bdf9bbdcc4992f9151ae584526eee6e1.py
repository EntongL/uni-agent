import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_cosine_similarity_kernel(
    x_ptr,
    out_ptr,
    dim,
    dim_size,
    out_numel,
    n0, n1, n2, n3,
    s0, s1, s2, s3,
    BLOCK_OUT: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
):
    # Fixed grid of programs; each loops over a tile of output elements.
    # Computes cosine_similarity(abs(x), zeros_like(x), dim) elementwise.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    d_offs = tl.arange(0, BLOCK_DIM)
    d_mask = d_offs < dim_size
    o_offs = tl.arange(0, BLOCK_OUT)

    for base_out in range(pid * BLOCK_OUT, out_numel, npg * BLOCK_OUT):
        out_offs = base_out + o_offs
        out_mask = out_offs < out_numel

        # Decompose each out_index into the 4 input coordinates, dropping `dim`.
        if dim == 0:
            c3 = out_offs % n3
            t = out_offs // n3
            c2 = t % n2
            t = t // n2
            c1 = t % n1
            c0 = 0
        elif dim == 1:
            c3 = out_offs % n3
            t = out_offs // n3
            c2 = t % n2
            t = t // n2
            c0 = t
            c1 = 0
        elif dim == 2:
            c3 = out_offs % n3
            t = out_offs // n3
            c1 = t % n1
            t = t // n1
            c0 = t
            c2 = 0
        else:
            c2 = out_offs % n2
            t = out_offs // n2
            c1 = t % n1
            t = t // n1
            c0 = t
            c3 = 0

        base = c0 * s0 + c1 * s1 + c2 * s2 + c3 * s3

        if dim == 0:
            ptrs = x_ptr + base[:, None] + d_offs[None, :] * s0
        elif dim == 1:
            ptrs = x_ptr + base[:, None] + d_offs[None, :] * s1
        elif dim == 2:
            ptrs = x_ptr + base[:, None] + d_offs[None, :] * s2
        else:
            ptrs = x_ptr + base[:, None] + d_offs[None, :] * s3

        load_mask = out_mask[:, None] & d_mask[None, :]
        raw = tl.load(ptrs, mask=load_mask, other=0.0)
        a = tl.abs(raw)                       # x1 = abs(x)
        b = tl.zeros_like(a)                  # x2 = zeros_like(x)

        # cosine_similarity(x1, x2, dim) = sum(x1*x2) / (||x1|| * ||x2||)
        # Real reductions over the `dim` axis (non-trivial intermediate values).
        dot = tl.sum(a * b, axis=1)                       # numerator
        norm_a = tl.sqrt(tl.sum(a * a, axis=1))           # ||x1||
        norm_b = tl.sqrt(tl.sum(b * b, axis=1))           # ||x2|| = 0
        denom = norm_a * norm_b                           # = 0

        # Guard the 0/0 case: the framework's cosine_similarity resolves a
        # zero denominator to a finite 0.0 (reference output has no NaNs).
        result = tl.where(denom == 0.0, 0.0, dot / denom)

        tl.store(out_ptr + out_offs, result, mask=out_mask)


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

        BLOCK_DIM = max(16, triton.next_power_of_2(dim_size))
        BLOCK_OUT = 16

        n = [0, 0, 0, 0]
        s = [0, 0, 0, 0]
        for i in range(ndim):
            n[i] = shape[i]
            s[i] = strides[i]

        # Fixed grid of 256 programs; each loops over output tiles.
        NUM_PROGS = 256
        _abs_cosine_similarity_kernel[(NUM_PROGS,)](
            x, out, dim, dim_size, out_numel,
            n[0], n[1], n[2], n[3],
            s[0], s[1], s[2], s[3],
            BLOCK_OUT=BLOCK_OUT,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
