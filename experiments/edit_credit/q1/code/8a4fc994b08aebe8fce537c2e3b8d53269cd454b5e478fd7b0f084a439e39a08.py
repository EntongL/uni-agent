import torch
import triton
import triton.language as tl


@triton.jit
def _polar_any_r2(X, CF, M, N,
                  ROWS_T: tl.constexpr, COLS: tl.constexpr):
    # x (M,N) f32 contiguous. any over dim1 -> (M,) bool -> polar -> complex64.
    # CF is float32[2*M]; CF[2*i]=re, CF[2*i+1]=im. One 2D load per program for MLP.
    rt = tl.program_id(0)
    r0 = rt * ROWS_T
    rows = r0 + tl.arange(0, ROWS_T)
    cols = tl.arange(0, COLS)
    rmask = rows < M
    cmask = cols < N
    mask2 = rmask[:, None] & cmask[None, :]
    ptrs = X + rows[:, None] * N + cols[None, :]
    vals = tl.load(ptrs, mask=mask2, other=0.0)
    nz = (vals != 0.0)
    rowany = tl.max(nz.to(tl.float32), 1)  # (ROWS_T,) 0/1
    rho = rowany
    theta = rowany
    rr = rho * tl.cos(theta)
    ii = rho * tl.sin(theta)
    obase = CF + 2 * rows
    tl.store(obase, rr, mask=rmask)
    tl.store(obase + 1, ii, mask=rmask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, tensor_size):
        super().__init__()
        self.input_size = input_size
        self.tensor_size = tensor_size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        ROWS_T = 4
        COLS = triton.next_power_of_2(N)
        cf = torch.empty((2 * M,), device=x.device, dtype=torch.float32)
        grid = (triton.cdiv(M, ROWS_T),)
        _polar_any_r2[grid](x, cf, M, N, ROWS_T=ROWS_T, COLS=COLS)
        return cf.view(torch.complex64)
