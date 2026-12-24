import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unified_kernel(X_PTR, SET_PTR, DEG_PTR, RAD_OUT_PTR, ISIN_OUT_PTR,
                    X_TOTAL, DEG_TOTAL,
                    X_BLOCK: tl.constexpr, N_SET: tl.constexpr, D_BLOCK: tl.constexpr):
    pid = tl.program_id(0)

    # Isin membership computation on X tile
    x_off = pid * X_BLOCK + tl.arange(0, X_BLOCK)
    x_valid = x_off < X_TOTAL
    xv = tl.load(X_PTR + x_off, mask=x_valid, other=0.0)

    hit_acc = tl.zeros([X_BLOCK], dtype=tl.float32)
    for k in tl.static_range(N_SET):
        ref_scalar = tl.load(SET_PTR + k)
        is_eq = (xv == ref_scalar).to(tl.float32)
        hit_acc = hit_acc + is_eq

    tl.store(ISIN_OUT_PTR + x_off, hit_acc, mask=x_valid)

    # Deg2rad: all programs compute identical radian values and store them
    # (idempotent writes to same addresses with same values)
    d_idx = tl.arange(0, D_BLOCK)
    d_valid = d_idx < DEG_TOTAL
    deg_raw = tl.load(DEG_PTR + d_idx, mask=d_valid, other=0.0)
    pi_val = 3.14159265358979323846
    recip_180 = 0.0055555555555555555555555555555556
    rad_result = (deg_raw * recip_180) * pi_val
    tl.store(RAD_OUT_PTR + d_idx, rad_result, mask=d_valid)


class ModelNew(nn.Module):
    def __init__(self, input_shape, isin_values, degree_values):
        super().__init__()
        self.input_shape = input_shape
        self.isin_values = nn.Parameter(torch.tensor(isin_values).to(torch.float32))
        self.degree_values = nn.Parameter(torch.tensor(degree_values).to(torch.float32))

    def forward(self, x):
        x_1d = x.contiguous().reshape(-1)
        x_n = x_1d.numel()
        set_p = self.isin_values
        n_set = set_p.numel()
        deg_p = self.degree_values
        deg_n = deg_p.numel()

        isin_buf = torch.empty(x_n, dtype=torch.float32, device=x.device)
        rad_buf = torch.empty(deg_n, dtype=torch.float32, device=x.device)

        XB = 1024
        D_B = max(triton.next_power_of_2(deg_n), 2)
        n_prog = triton.cdiv(x_n, XB)

        _unified_kernel[(n_prog,)](
            x_1d, set_p, deg_p, rad_buf, isin_buf,
            x_n, deg_n,
            X_BLOCK=XB, N_SET=n_set, D_BLOCK=D_B,
        )
        return rad_buf
