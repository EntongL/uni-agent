import torch
import triton
import triton.language as tl


@triton.jit
def _gather_flip_kernel(
    X, IDX, OUT,
    XN, XM,          # input shape (dim0, dim1)
    N, M,            # idx shape (N, M) == output shape
    DIM,
    BLOCK_M: tl.constexpr,
):
    # out has shape (N, M) == idx.shape.
    # torch.gather(input, dim, idx):
    #   dim=0: out[i,j] = X[idx[i,j], j]
    #   dim=1: out[i,j] = X[i, idx[i,j]]
    # then flip along DIM:
    #   dim=0: out2[i,j] = out[N-1-i, j] = X[idx[N-1-i, j], j]
    #   dim=1: out2[i,j] = out[i, M-1-j] = X[i, idx[i, M-1-j]]
    i = tl.program_id(0)
    m0 = tl.program_id(1) * BLOCK_M
    offs_m = m0 + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

    if DIM == 0:
        # out2[i, j] = X[idx[N-1-i, j], j]
        i_src = N - 1 - i
        idx = tl.load(IDX + i_src * M + offs_m, mask=mask_m, other=0)
        # X[idx, j] with j = offs_m ; X row stride = XM
        x_ptrs = X + idx * XM + offs_m
        vals = tl.load(x_ptrs, mask=mask_m, other=0.0)
        tl.store(OUT + i * M + offs_m, vals, mask=mask_m)
    else:
        # out2[i, j] = X[i, idx[i, M-1-j]]
        j_src = M - 1 - offs_m
        idx = tl.load(IDX + i * M + j_src, mask=mask_m, other=0)
        # X[i, idx] ; X row stride = XM
        x_ptrs = X + i * XM + idx
        vals = tl.load(x_ptrs, mask=mask_m, other=0.0)
        tl.store(OUT + i * M + offs_m, vals, mask=mask_m)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, input_tensor, gather_indices):
        x = input_tensor
        idx = gather_indices
        XN, XM = x.shape
        N, M = idx.shape
        out = torch.empty((N, M), dtype=x.dtype, device=x.device)

        BLOCK_M = 128
        grid = (N, triton.cdiv(M, BLOCK_M))
        _gather_flip_kernel[grid](
            x, idx, out,
            XN, XM,
            N, M,
            self.dim,
            BLOCK_M=BLOCK_M,
        )
        return out
