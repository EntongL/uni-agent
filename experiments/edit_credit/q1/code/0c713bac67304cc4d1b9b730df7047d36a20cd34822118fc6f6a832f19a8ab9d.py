import torch
import triton
import triton.language as tl


@triton.jit
def _flip_clip_kernel(
    x_ptr, out_ptr,
    M, N, P, Q,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = M * N * P * Q
    mask = offs < total

    # row-major index decompose: out index = i*NPQ + j*PQ + k*Q + l
    NPQ = N * P * Q
    PQ = P * Q
    i = offs // NPQ
    rem = offs % NPQ
    j = rem // PQ
    rem2 = rem % PQ
    k = rem2 // Q
    l = rem2 % Q

    # flip dims 0 and 1: out[i,j,k,l] = x[M-1-i, N-1-j, k, l]
    fi = M - 1 - i
    fj = N - 1 - j
    src = fi * NPQ + fj * PQ + k * Q + l

    xval = tl.load(x_ptr + src, mask=mask)
    xval = tl.maximum(tl.minimum(xval, 1.0), -1.0)
    tl.store(out_ptr + offs, xval, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        assert x.dim() == 4, "expected 4D input"
        M, N, P, Q = shape
        total = M * N * P * Q
        out = torch.empty_like(x)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _flip_clip_kernel[grid](x, out, M, N, P, Q, BLOCK_SIZE=BLOCK_SIZE)
        return out
