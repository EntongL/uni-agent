import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    X, Y,
    r, C, N,
    BLOCK_SIZE: tl.constexpr,
):
    # Flat gather for torch.repeat_interleave(x, r, dim=0), x is [M, C] (r | C).
    #   out flat o = t*C + c,  t in [0, r*M),  c in [0, C)
    #   src flat = (t // r)*C + (t % r)*C + c
    #   Let q = t // r, k = t % r.  With c = o % C (exact since r | C):
    #       k = (o - c) // C % r   (exact division by C, no division by r)
    #       src = (o - c - k*C) // C * C + k*C + c
    pid = tl.program_id(0)
    o = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = o < N

    c = o % C
    k = (o - c) // C % r
    q = (o - c - k * C) // C
    in_off = q * C + k * C + c

    v = tl.load(X + in_off, mask=mask)
    tl.store(Y + o, v, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        r = int(self.repeat_times)
        orig_ndim = x.dim()

        if x.dim() == 0:
            x = x.reshape(1)
        if x.dim() == 1:
            x = x.reshape(x.shape[0], 1)
        M = x.shape[0]
        C = x.numel() // M
        x2 = x.reshape(M, C).contiguous()
        K = r * M
        N = K * C
        y = torch.empty((K, C), device=x2.device, dtype=x2.dtype)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _repeat_interleave_kernel[grid](x2, y, r, C, N, BLOCK_SIZE=BLOCK_SIZE)

        if orig_ndim == 0:
            return y.reshape(1)
        if orig_ndim == 1:
            return y.reshape(K)
        return y.reshape(K, *x.shape[1:])
