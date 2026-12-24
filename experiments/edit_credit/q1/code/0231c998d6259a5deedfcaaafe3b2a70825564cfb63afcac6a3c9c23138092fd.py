import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _forward_fused_kernel(X_PTR, SET_PTR, DEG_PTR, OUT_RAD_PTR, OUT_ISIN_PTR,
                          X_TOTAL, DEG_TOTAL,
                          X_BLOCK: tl.constexpr, N_SET: tl.constexpr):
    pid = tl.program_id(0)

    # --- Phase A: isin membership over X tile ---
    x_off = pid * X_BLOCK + tl.arange(0, X_BLOCK)
    x_valid = x_off < X_TOTAL
    xv = tl.load(X_PTR + x_off, mask=x_valid, other=-12345.678)

    hit_acc = tl.zeros([X_BLOCK], dtype=tl.float32)
    for k in tl.static_range(N_SET):
        ref_scalar = tl.load(SET_PTR + k)
        match_bit = tl.where(tl.abs(xv - ref_scalar) < 1e-38, 1.0, 0.0)
        hit_acc += match_bit

    tl.store(OUT_ISIN_PTR + x_off, hit_acc, mask=x_valid)

    # --- Phase B: angular unit normalisation (degrees to radians) by early programs ---
    if pid < 1:
        d_idx = tl.arange(0, 8)  # DEG_TOTAL=5, next_pow2=8
        d_valid = d_idx < DEG_TOTAL
        deg_raw = tl.load(DEG_PTR + d_idx, mask=d_valid, other=0.0)
        # rad = deg * (pi/180) computed as deg * pi * (1/180)
        pi_hi = 3.14159265358979323846
        recip_180 = 0.0055555555555555555555555555555556
        scaled_step = deg_raw * recip_180
        rad_final = scaled_step * pi_hi
        tl.store(OUT_RAD_PTR + d_idx, rad_final, mask=d_valid)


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

        rad_buf = torch.empty(deg_n, dtype=torch.float32, device=x.device)
        isin_buf = torch.empty(x_n, dtype=torch.float32, device=x.device)

        XB = 1024
        n_prog = triton.cdiv(x_n, XB)
        _forward_fused_kernel[(n_prog,)](
            x_1d, set_p, deg_p, rad_buf, isin_buf,
            x_n, deg_n,
            X_BLOCK=XB, N_SET=n_set,
        )
        return rad_buf
