import torch
import triton
import triton.language as tl


@triton.jit
def _sigmoid_kernel(x_ptr, y_ptr, out_ptr,
                    M, N,
                    BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    mx = rm < M
    ny = rn < N

    xv = tl.load(x_ptr + rm, mask=mx, other=0.0)
    yv = tl.load(y_ptr + rn, mask=ny, other=0.0)

    sig_x = tl.sigmoid(xv)  # (BM,)
    sig_y = tl.sigmoid(yv)  # (BN,)

    # broadcast: X[i,j] = sig_x[i], Y[i,j] = sig_y[j]
    sx = tl.broadcast_to(sig_x[:, None], (BM, BN))
    sy = tl.broadcast_to(sig_y[None, :], (BM, BN))

    mask2d = mx[:, None] & ny[None, :]
    # out is flat (M*N, 2); treat as 1-D. flat row index = i*N + j.
    flat = rm[:, None] * N + rn[None, :]
    base = flat * 2

    tl.store(out_ptr + base + 0, sx, mask=mask2d)
    tl.store(out_ptr + base + 1, sy, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, in_size, out_size):
        super().__init__()
        self.in_size = in_size
        self.out_size = out_size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M = x.numel()
        N = y.numel()
        out = torch.empty((M * N, 2), dtype=x.dtype, device=x.device)

        BM = 16
        BN = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _sigmoid_kernel[grid](x, y, out, M, N, BM=BM, BN=BN)
        return out
