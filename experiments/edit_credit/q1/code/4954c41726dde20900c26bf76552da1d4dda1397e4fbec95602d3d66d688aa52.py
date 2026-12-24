import torch
import triton
import triton.language as tl


@triton.jit
def _stack_add_kernel(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    M, N, K, dim,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # Output shape is the input (M, N, K) with a new size-3 axis inserted
    # at position `dim`. Total elements = 3 * M * N * K.
    total = 3 * M * N * K
    for off in range(pid * BLOCK, total, tl.num_programs(0) * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total

        # Decompose the linear output index into the four output coordinates
        # (c0, c1, c2, s) where s in {0,1,2} is the stacked axis value.
        if dim == 0:
            s = idx // (M * N * K)
            r = idx % (M * N * K)
            c0 = r // (N * K)
            r = r % (N * K)
            c1 = r // K
            c2 = r % K
        elif dim == 1:
            c0 = idx // (3 * N * K)
            r = idx % (3 * N * K)
            s = r // (N * K)
            r = r % (N * K)
            c1 = r // K
            c2 = r % K
        elif dim == 2:
            c0 = idx // (3 * N * K)
            r = idx % (3 * N * K)
            c1 = r // (3 * K)
            r = r % (3 * K)
            s = r // K
            c2 = r % K
        else:
            # dim == 3: trailing stacked axis.
            c0 = idx // (3 * N * K)
            r = idx % (3 * N * K)
            c1 = r // (3 * K)
            r = r % (3 * K)
            c2 = r // 3
            s = r % 3

        # All three sources are contiguous (M, N, K) tensors, so the source
        # index depends only on the non-stacked coordinates.
        src = (c0 * N + c1) * K + c2

        if s == 0:
            val = tl.load(x_ptr + src, mask=mask)
        elif s == 1:
            val = tl.load(t1_ptr + src, mask=mask)
        else:
            val = tl.load(t2_ptr + src, mask=mask)

        val = val + 1.0
        tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape, dim):
        super().__init__()
        self.tensor1 = torch.nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = torch.nn.Parameter(torch.randn(tensor2_shape))
        self.dim = dim

    def forward(self, x):
        shape = list(x.shape)
        dim = self.dim
        out_shape = list(shape)
        out_shape.insert(dim, 3)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        M, N, K = shape[0], shape[1], shape[2]
        BLOCK = 1024
        grid = (256,)
        _stack_add_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            M, N, K, dim,
            BLOCK=BLOCK,
        )
        return out
