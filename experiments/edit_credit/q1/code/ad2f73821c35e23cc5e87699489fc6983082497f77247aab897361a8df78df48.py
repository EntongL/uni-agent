import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT,
                     S, C, D,
                     S_C_D,
                     NEG_INF):
    # 2D grid: (R*S, D).  Each program handles one output element (row, col, d)
    # by looping over the channel axis (dim=2, size C) with scalar loads and
    # accumulating the max in Python (guaranteed reduction semantics).
    pid = tl.program_id(0)
    d = tl.program_id(1)

    col = pid % S
    base = pid * S_C_D + d  # (row*S + col) * C*D + d  (pid == row*S+col)

    m = NEG_INF
    x_ptr = X + base
    for c in range(0, C):
        val = tl.load(x_ptr)
        if val > m:
            m = val
        x_ptr = x_ptr + D

    r = tl.log2(m)
    out_ptr = OUT + (pid * D + d)
    tl.store(out_ptr, r)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        R, S, C, D = x.shape
        x = x.contiguous()
        out = torch.empty((R, S, 1, D), device=x.device, dtype=x.dtype)

        neg_inf = torch.tensor(float("-inf"), device=x.device, dtype=x.dtype)

        grid = (R * S, D)
        _max_log2_kernel[grid](x, out, S, C, D,
                               S_C_D=C * D,
                               NEG_INF=neg_inf)
        return out
