import torch
import triton
import triton.language as tl


@triton.jit
def _stack_add_kernel(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    M, N, K,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # Output is the input (M, N, K) with a size-3 stacked axis inserted at
    # self.dim, so total elements = 3 * M * N * K.
    total = 3 * M * N * K
    V = M * N * K
    for off in range(pid * BLOCK, total, tl.num_programs(0) * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total

        # Decompose the linear output index into (i, j, k) over the logical
        # (M, N, K) layout.
        i = idx // (N * K)
        rem = idx % (N * K)
        j = rem // K
        k = rem % K

        # Because the three stacked sources are contiguous (M, N, K) blocks,
        # the sum (i + j + k) carries exactly one carry into the stacked
        # axis: s = (i+j+k) // V selects the source tensor and
        # lin = (i+j+k) % V is the offset inside that source.
        s = (i + j + k) // V
        lin = (i + j + k) % V
        a = lin // (N * K)
        rem2 = lin % (N * K)
        b = rem2 // K
        c = rem2 % K
        src = (a * N + b) * K + c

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
            M, N, K,
            BLOCK=BLOCK,
        )
        return out
