import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_index_select_kernel(X, IDX, OUT,
                                  M, K, J,
                                  BLOCK_M: tl.constexpr, BLOCK_J: tl.constexpr):
    # X: (M, K)
    # IDX: (J,) indices into K
    # OUT: (M, J)
    pid_m = tl.program_id(0)
    pid_j = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_j = tl.arange(0, BLOCK_J)

    idx_j = tl.load(IDX + pid_j * BLOCK_J + offs_j,
                    mask=offs_j < J, other=0)

    mask_m = offs_m[:, None] < M
    mask_j = offs_j[None, :] < J

    # gather X[m, idx_j[k]]
    ptr = X + offs_m[:, None] * K + idx_j[None, :]
    x = tl.load(ptr, mask=mask_m & mask_j, other=0.)

    # softplus = log(1 + exp(x))
    soft = tl.log(1. + tl.exp(x))

    optr = OUT + offs_m[:, None] * J + offs_j[None, :]
    tl.store(optr, soft, mask=mask_m & mask_j)


class ModelNew(nn.Module):
    def __init__(self, input_size, index_dim):
        super().__init__()
        self.input_size = input_size
        self.index_dim = index_dim

    def forward(self, x, index_tensor):
        M, K = x.shape
        J = index_tensor.shape[0]
        out = torch.empty((M, J), device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        BLOCK_J = max(1, triton.next_power_of_2(J))
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(J, BLOCK_J))
        _softplus_index_select_kernel[grid](x, index_tensor, out, M, K, J,
                                            BLOCK_M=BLOCK_M, BLOCK_J=BLOCK_J)
        return out
