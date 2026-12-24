import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_logical_or_kernel(x_ptr, y_ptr, out_ptr,
                              I, J, K,
                              BLOCK_J: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    pid_k = tl.program_id(2)

    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    mask_j = offs_j < J
    mask_k = offs_k < K
    mask_jk = mask_j[:, None] & mask_k[None, :]

    # x[i, j] shape (BLOCK_J,)
    x_val = tl.load(x_ptr + pid_i * J + offs_j, mask=mask_j, other=0)
    # y[i, k] shape (BLOCK_K,)
    y_val = tl.load(y_ptr + pid_i * K + offs_k, mask=mask_k, other=0)

    # outer product: (BLOCK_J, BLOCK_K)
    prod = x_val[:, None] * y_val[None, :]
    # logical_or(prod, prod) == (prod != 0)
    res = (prod != 0)

    out_offs = (pid_i * J + offs_j)[:, None] * K + offs_k[None, :]
    tl.store(out_ptr + out_offs, res, mask=mask_jk)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        I, J = x.shape
        _, K = y.shape
        out = torch.empty((I, J, K), device=x.device, dtype=torch.bool)

        BLOCK_J = triton.next_power_of_2(max(1, J))
        BLOCK_K = triton.next_power_of_2(max(1, K))

        grid = (I, triton.cdiv(J, BLOCK_J), triton.cdiv(K, BLOCK_K))
        _einsum_logical_or_kernel[grid](x, y, out, I, J, K,
                                        BLOCK_J=BLOCK_J, BLOCK_K=BLOCK_K)
        return out
