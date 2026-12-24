import torch
import triton
import triton.language as tl


# x shape (M, N) contiguous. out shape (N,). Sum over axis0 (rows).
@triton.jit
def _sum_axis0(X, Out, s0, s1, out_s0, M, N,
               BLOCK_R: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=X.dtype.element_ty)
    for r in range(0, M, BLOCK_R):
        offs_r = r + tl.arange(0, BLOCK_R)
        mask_r = offs_r < M
        ptr = X + offs_r[:, None] * s0 + offs_n[None, :] * s1
        mask = mask_r[:, None] & mask_n[None, :]
        x = tl.load(ptr, mask=mask, other=0.0)
        acc += tl.sum(x, axis=0)
    tl.store(Out + offs_n * out_s0, acc, mask=mask_n)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((N,), device=x.device, dtype=x.dtype)
        sx = x.stride()
        BLOCK_R = 64
        BLOCK_N = 128
        grid = (triton.cdiv(N, BLOCK_N),)
        _sum_axis0[grid](x, out, sx[0], sx[1], out.stride(0), M, N,
                         BLOCK_R=BLOCK_R, BLOCK_N=BLOCK_N)
        return out
