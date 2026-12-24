import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_rows_kernel(x_ptr, out_ptr, M, N, K,
                               BLOCK_K: tl.constexpr):
    r = tl.program_id(0)
    kb = tl.arange(0, BLOCK_K)
    kmask = kb < K
    xoff = r * N + (r + kb)
    x = tl.load(x_ptr + xoff, mask=kmask, other=0.0)
    neginf = tl.cast(-float("inf"), x.dtype)
    isneginf = (x == neginf).to(tl.float32)
    ooff = r * K + kb
    tl.store(out_ptr + ooff, isneginf, mask=kmask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        K = min(M, N)
        out = torch.empty((M, K), dtype=torch.float32, device=x.device)
        BLOCK_K = max(triton.next_power_of_2(K), 1)
        _isneginf_diag_rows_kernel[(M,)](x, out, M, N, K, BLOCK_K=BLOCK_K)
        return [out[i] for i in range(M)]
