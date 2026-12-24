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
    total = 3 * M * N * K
    for off in range(pid * BLOCK, total, tl.num_programs(0) * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total

        # Decompose the output linear index into (s, a, b, c) where
        # s is the stack slot (0/1/2) and (a,b,c) is the index inside
        # one of the M x N x K input tensors.
        if dim == 0:
            s = idx // (M * N * K)
            lin = idx % (M * N * K)
        elif dim == 1:
            s = (idx // (N * K)) % 3
            lin = (idx // (3 * N * K)) * (N * K) + (idx % (N * K))
        else:
            s = (idx // K) % 3
            lin = (idx // (3 * K)) * K + (idx % K)

        a = lin // (N * K)
        rem = lin % (N * K)
        b = rem // K
        c = rem % K
        src = (a * N + b) * K + c

        vx = tl.load(x_ptr + src, mask=mask)
        v1 = tl.load(t1_ptr + src, mask=mask)
        v2 = tl.load(t2_ptr + src, mask=mask)

        val = tl.where(s == 0, vx, tl.where(s == 1, v1, v2))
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
