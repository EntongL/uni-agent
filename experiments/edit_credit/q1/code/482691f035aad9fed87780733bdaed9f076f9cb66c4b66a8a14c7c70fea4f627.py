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
    total = 3 * M * N * K
    V = M * N * K
    nprog = tl.num_programs(0)
    for off in range(pid * BLOCK, total, nprog * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total

        i = idx // (N * K)
        rem = idx % (N * K)
        j = rem // K
        k = rem % K

        # Carry-based source selection: (i + j + k) rolls one unit into the
        # stacked axis, so s picks the tensor and lin the offset within it.
        s = (i + j + k) // V
        lin = (i + j + k) % V
        a = lin // (N * K)
        r2 = lin % (N * K)
        b = r2 // K
        c = r2 % K
        src = (a * N + b) * K + c

        if s == 0:
            val = tl.load(x_ptr + src, mask=mask)
        elif s == 1:
            val = tl.load(t1_ptr + src, mask=mask)
        else:
            val = tl.load(t2_ptr + src, mask=mask)

        tl.store(out_ptr + idx, val + 1.0, mask=mask)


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
        BLOCK = 256
        grid = (256,)
        _stack_add_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            M, N, K,
            BLOCK=BLOCK,
        )
        return out
