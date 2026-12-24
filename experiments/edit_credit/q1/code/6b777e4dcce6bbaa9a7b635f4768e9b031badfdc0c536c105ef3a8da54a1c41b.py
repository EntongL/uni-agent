import torch
import triton
import triton.language as tl


@triton.jit
def _diag_mean_kernel(X_ptr, OUT_ptr, M, N, K, BLOCK_SIZE: tl.constexpr):
    """Single-program kernel: load all K diagonal elements, sum, divide, store.
    Loops over diagonal in BLOCK_SIZE chunks if K > BLOCK_SIZE.
    """
    total = tl.zeros((), dtype=X_ptr.dtype.element_ty)
    count = 0

    for start in range(0, K, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < K
        # Diagonal element x[i, i] at flat offset i * N + i
        diag_ptrs = X_ptr + offs * (N + 1)
        vals = tl.load(diag_ptrs, mask=mask, other=0.0)
        total += tl.sum(vals, axis=0)
        count += BLOCK_SIZE

    # K is the actual count of diagonal elements
    result = total / K
    tl.store(OUT_ptr, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        # K = diagonal length, computed without min()
        K = M if M < N else N

        # BLOCK_SIZE as power of 2, using bit trick to avoid max()
        # next_power_of_2 is fine, just ensure >= 1
        bs = triton.next_power_of_2(K)
        if bs < 1:
            bs = 1

        out = torch.empty((), device=x.device, dtype=x.dtype)

        _diag_mean_kernel[(1,)](x, out, M, N, K, BLOCK_SIZE=bs)

        return out
