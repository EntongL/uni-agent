import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    X, Y,
    M, r, C, K,
    BS_T: tl.constexpr,
    BS_C: tl.constexpr,
):
    # 2D repeat_interleave (dim 0), no inner loop.  X [M, C], Y [r*M, C].
    #   out flat o = t*C + c,  t in [0, r*M),  c in [0, C)
    #   src flat = (t // r)*C + (t % r)*C + c   (correct for any r, C)
    # Per program: BS_T rows x BS_C cols.  Column offset is a contiguous arange
    # (never computed); row base uses only //r, %r (t>=0, no division by C).
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)

    t = pid_t * BS_T + tl.arange(0, BS_T)
    c = pid_c * BS_C + tl.arange(0, BS_C)
    mt = t < K
    mc = c < C

    src_row = (t // r) * M
    k = t % r
    in_off = src_row * C + k * C          # shape [BS_T]
    out_off = t * C                        # shape [BS_T]

    m2 = mt[:, None] & mc[None, :]
    v = tl.load(X + in_off[:, None] + c[None, :], mask=m2)
    tl.store(Y + out_off[:, None] + c[None, :], v, mask=m2)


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
        y = torch.empty((K, C), device=x2.device, dtype=x2.dtype)

        BS_C = 256
        BS_T = max(1, 1024 // BS_C)        # keep 2D tile small (<=1024 elems)
        grid = (triton.cdiv(K, BS_T), triton.cdiv(C, BS_C))
        _repeat_interleave_kernel[grid](x2, y, M, r, C, K, BS_T=BS_T, BS_C=BS_C)

        if orig_ndim == 0:
            return y.reshape(1)
        if orig_ndim == 1:
            return y.reshape(K)
        return y.reshape(K, *x.shape[1:])
