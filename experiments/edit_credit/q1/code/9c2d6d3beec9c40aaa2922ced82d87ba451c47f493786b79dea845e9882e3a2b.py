import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(x_ptr, out_ptr, K, N,
                          BLOCK_K: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_K + tl.arange(0, BLOCK_K)
    kmask = offs < K
    # element (i, i) of the (M x N) row-major matrix is at offset i*(N+1)
    xoff = offs * (N + 1)
    x = tl.load(x_ptr + xoff, mask=kmask, other=0.0)
    # isneginf(x): True exactly when x equals the negative-infinity bit pattern.
    neginf = tl.cast(-float("inf"), x.dtype)
    isneginf = (x == neginf)  # bool
    tl.store(out_ptr + offs, isneginf, mask=kmask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        K = min(M, N)
        out = torch.empty(K, dtype=torch.bool, device=x.device)
        BLOCK_K = max(triton.next_power_of_2(K), 1)
        _isneginf_diag_kernel[(triton.cdiv(K, BLOCK_K),)](x, out, K, N,
                                                          BLOCK_K=BLOCK_K)
        return out
