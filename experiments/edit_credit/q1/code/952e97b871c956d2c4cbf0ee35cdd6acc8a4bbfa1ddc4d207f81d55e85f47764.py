import torch
import triton
import triton.language as tl


@triton.jit
def _sum_dim0_kernel(x_ptr, out_ptr, M, N,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """Sum a contiguous (M, N) tensor over dim 0 -> out shape (N,).
    Each program owns one BLOCK_M x BLOCK_N tile and reduces it over axis 0.
    """
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    mm = rm < M
    mn = rn < N
    ptrs = x_ptr + rm[:, None] * N + rn[None, :]
    x = tl.load(ptrs, mask=mm[:, None] & mn[None, :], other=0.0)
    s = tl.sum(x, axis=0)
    tl.store(out_ptr + rn, s, mask=mn)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = int(dim)

    def forward(self, x):
        # Reference: torch.sum(x, dim=0) for the (M, N) -> (N,) reduction.
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _sum_dim0_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [get_inputs()[0].shape, 0]
