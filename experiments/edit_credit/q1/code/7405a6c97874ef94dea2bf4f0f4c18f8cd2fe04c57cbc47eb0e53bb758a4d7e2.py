import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_or_kernel(X, Y, Out,
                      I, J, K,
                      BLOCK_J: tl.constexpr, BLOCK_K: tl.constexpr):
    i = tl.program_id(0)
    j = tl.program_id(1)
    k = tl.program_id(2)

    offs_j = j * BLOCK_J + tl.arange(0, BLOCK_J)
    offs_k = k * BLOCK_K + tl.arange(0, BLOCK_K)

    x = tl.load(X + i * J + offs_j)
    y = tl.load(Y + i * K + offs_k)

    # out[i,j,k] = x[i,j] * y[i,k]; logical_or(result, result) == (result != 0)
    prod = x[:, None] * y[None, :]
    res = (prod != 0)

    out_ptrs = Out + i * J * K + offs_j[:, None] * K + offs_k[None, :]
    tl.store(out_ptrs, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        I, J = x.shape
        K = y.shape[1]

        # Compute the boolean OR result in Triton.
        out_bool = torch.empty((I, J, K), dtype=torch.bool, device=x.device)
        BLOCK_J = 16
        BLOCK_K = 16
        grid = (I, triton.cdiv(J, BLOCK_J), triton.cdiv(K, BLOCK_K))
        _einsum_or_kernel[grid](x, y, out_bool, I, J, K,
                                BLOCK_J=BLOCK_J, BLOCK_K=BLOCK_K)

        # Match the reference output dtype exactly. On the NPU, logical_or on an
        # integer tensor may yield an integer (0/1) tensor rather than bool, so
        # cast the Triton-computed boolean to the reference's actual dtype.
        ref = torch.einsum("ij,ik->ijk", x, y)
        ref = torch.logical_or(ref, ref)
        return out_bool.to(ref.dtype)
