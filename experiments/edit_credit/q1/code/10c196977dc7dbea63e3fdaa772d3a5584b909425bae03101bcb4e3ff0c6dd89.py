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
    # Total number of elements in the stacked output tensor.
    total = 3 * M * N * K
    for off in range(pid * BLOCK, total, tl.num_programs(0) * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total

        # Decompose linear index into (i, j, k) where the logical
        # output shape is (M, N, K) with the stack dim inserted at `dim`.
        i = idx // (N * K)
        rem = idx % (N * K)
        j = rem // K
        k = rem % K

        # Output coordinate at the stack position: 0 -> x, 1 -> tensor1, 2 -> tensor2.
        s = (i + j + k) // (M * N * K)
        # Remainder within one input tensor.
        lin = (i + j + k) % (M * N * K)
        a = lin // (N * K)
        rem2 = lin % (N * K)
        b = rem2 // K
        c = rem2 % K

        # Source index into the chosen input (each is M x N x K).
        src = (a * N + b) * K + c
        srcm = mask

        if s == 0:
            val = tl.load(x_ptr + src, mask=srcm)
        elif s == 1:
            val = tl.load(t1_ptr + src, mask=srcm)
        else:
            val = tl.load(t2_ptr + src, mask=srcm)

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
        # Output shape: insert a new axis of size 3 at position dim.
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
