import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(x_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    e = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = e < N * (N + 1) // 2

    # Inverse of prefix_k = (N-k)*(N-k+1)//2 (k = number of completed rows)
    # k = N - ceil((sqrt(8e+1) - 1) / 2)
    e64 = e.to(tl.float64)
    inner = (tl.sqrt(8.0 * e64 + 1.0) - 1.0) / 2.0
    k = N - tl.ceil(inner).to(tl.int64)
    k = tl.where(mask, k, 0)
    k = tl.maximum(k, 0)
    k = tl.minimum(k, N)

    r = k
    c = e - (N - k) * (N - k + 1) // 2

    # Guard against any float64 rounding slip in the inverse (rare; cheap fixup).
    start_k = (N - k) * (N - k + 1) // 2
    start_kp1 = (N - (k + 1)) * (N - (k + 1) + 1) // 2
    k = tl.where(start_k > e, k + 1, k)
    k = tl.where((N - k) * (N - k + 1) // 2 > e, k - 1, k)
    k = tl.where(k < 0, 0, k)
    k = tl.where(k > N, N, k)
    r = k
    c = e - (N - k) * (N - k + 1) // 2

    src = r * N + c
    val = tl.load(x_ptr + src, mask=mask)
    tl.store(out_ptr + e, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        M, N = x.shape
        numel = N * (N + 1) // 2
        out = torch.empty(numel, dtype=x.dtype, device=x.device)
        if numel == 0:
            return out
        BLOCK_SIZE = 256
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _triu_masked_select_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
