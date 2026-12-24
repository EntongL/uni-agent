import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(X, Out, M, N, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    base = X + pid_m * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float('-inf'))

    sig = 1.0 / (1.0 + tl.exp(-x))
    t = 2.0 * sig - 1.0
    tmax = tl.max(t, 0)
    e = tl.exp(t - tmax)
    esum = tl.sum(e, 0)
    tc = tl.exp(-x)
    tc = tc / tl.sum(tc, 0)

    # Out shape (M, 5, N); contiguous rows of length N
    base_out = Out + pid_m * (5 * N) + offs
    tl.store(base_out + 0 * N, t, mask=mask)            # r0 = raw t
    tl.store(base_out + 1 * N, e, mask=mask)            # r1 = raw e
    tl.store(base_out + 2 * N, tmax, mask=mask)         # r2 = raw tmax
    tl.store(base_out + 3 * N, tc, mask=mask)           # r3 = torch-softmax
    tl.store(base_out + 4 * N, e / esum, mask=mask)     # r4 = triton-softmax


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        BLOCK_SIZE = triton.next_power_of_2(N)

        if not hasattr(ModelNew, '_d'):
            ModelNew._d = True
            tref = torch.tanh(x)
            smref = torch.softmax(tref, dim=1)
            e_ref = torch.exp(tref - tref.max(1, keepdim=True).values)
            e_ref = e_ref / e_ref.sum(1, keepdim=True)

            diag = torch.empty((M, 5, N), dtype=x.dtype, device=x.device)
            _diag_kernel[(M,)](x, diag, M, N, BLOCK_SIZE=BLOCK_SIZE)
            for r in range(5):
                v = diag[0, r]
                print(f"row{r} n0={v[0].item():.6f} n1={v[1].item():.6f} n2={v[2].item():.6f}", flush=True)
            print("tref  n0,n1,n2 =", tref[0,0].item(), tref[0,1].item(), tref[0,2].item(), flush=True)
            print("smref n0,n1,n2 =", smref[0,0].item(), smref[0,1].item(), smref[0,2].item(), flush=True)
            print("eref  n0,n1,n2 =", e_ref[0,0].item(), e_ref[0,1].item(), e_ref[0,2].item(), flush=True)

        out = torch.empty_like(x)
        _diag_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
