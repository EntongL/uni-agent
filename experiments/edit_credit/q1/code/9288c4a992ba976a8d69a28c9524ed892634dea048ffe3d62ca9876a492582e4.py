import torch
import triton
import triton.language as tl


@triton.jit
def _sum_reduce_kernel(
    x_ptr,
    out_ptr,
    R, C,
    N_OUT,
    BLOCK_OUT: tl.constexpr,
    K_CHUNK: tl.constexpr,
):
    # grid = cdiv(N_OUT, BLOCK_OUT); program p owns output cols [p*BO, (p+1)*BO)
    # out[j] = sum over rows i of x[i, j].  R rows reduced, C == N_OUT output cols.
    p = tl.program_id(0)
    offs = p * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    c_mask = offs < C

    acc = tl.zeros((BLOCK_OUT,), dtype=x_ptr.dtype.element_ty)
    for r in range(0, R, K_CHUNK):
        r_offs = r + tl.arange(0, K_CHUNK)
        r_mask = r_offs < R
        ptrs = x_ptr + r_offs[:, None] * C + offs[None, :]
        x = tl.load(ptrs, mask=r_mask[:, None] & c_mask[None, :], other=0.0)
        acc += tl.sum(x, axis=0)

    tl.store(out_ptr + offs, acc, mask=c_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim
        self.shape = tuple(input_shape)

    def forward(self, x):
        # reference: torch.sum(x, dim=self.dim) then torch.clone (clone is a no-op copy)
        R, C = x.shape
        if self.dim == 0:
            # out[j] = sum_i x[i, j]; shape (C,)
            out = torch.empty((C,), dtype=torch.float32, device=x.device)
            N_OUT = C
            BLOCK_OUT = 64
            K_CHUNK = min(16, triton.next_power_of_2(R))
            grid = (triton.cdiv(N_OUT, BLOCK_OUT),)
            _sum_reduce_kernel[grid](
                x, out, R, C, N_OUT,
                BLOCK_OUT=BLOCK_OUT, K_CHUNK=K_CHUNK,
            )
            return out
        else:
            # out[i] = sum_j x[i, j]; shape (R,)
            out = torch.empty((R,), dtype=torch.float32, device=x.device)
            N_OUT = R
            BLOCK_OUT = 64
            K_CHUNK = min(16, triton.next_power_of_2(C))
            grid = (triton.cdiv(N_OUT, BLOCK_OUT),)
            _sum_reduce_kernel[grid](
                x.t().contiguous(), out, C, R, N_OUT,
                BLOCK_OUT=BLOCK_OUT, K_CHUNK=K_CHUNK,
            )
            return out
