import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_logical_or_kernel(x_ptr, y_ptr, out_ptr,
                              I, J, K,
                              BLOCK_J: tl.constexpr, BLOCK_K: tl.constexpr):
    i = tl.program_id(0)
    j = tl.program_id(1)
    k = tl.program_id(2)

    j_off = j * BLOCK_J + tl.arange(0, BLOCK_J)
    k_off = k * BLOCK_K + tl.arange(0, BLOCK_K)

    x_row = tl.load(x_ptr + i * J + j_off)
    y_row = tl.load(y_ptr + i * K + k_off)

    # literal reference semantics: einsum("ij,ik->ijk") then logical_or(r, r)
    prod = x_row[:, None] * y_row[None, :]
    nz = (prod != 0)

    out_off = (i * J * K) + (j_off[:, None] * K) + k_off[None, :]
    tl.store(out_ptr + out_off, nz)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        I, J = x.shape
        _, K = y.shape
        out = torch.empty((I, J, K), dtype=torch.bool, device=x.device)

        BLOCK_J = 16
        BLOCK_K = 16
        grid = (I, triton.cdiv(J, BLOCK_J), triton.cdiv(K, BLOCK_K))
        _einsum_logical_or_kernel[grid](x, y, out, I, J, K,
                                        BLOCK_J=BLOCK_J, BLOCK_K=BLOCK_K)
        return out
