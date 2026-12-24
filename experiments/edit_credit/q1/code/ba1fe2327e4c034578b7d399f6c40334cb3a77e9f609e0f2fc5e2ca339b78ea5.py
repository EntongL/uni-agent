import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deg2rad_elementwise(D_IN, D_OUT, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < n_elem
    vals = tl.load(D_IN + idx, mask=mask)
    pi_const = 3.14159265358979323846264338327950288
    scale = pi_const / 180.0
    result = vals * scale
    tl.store(D_OUT + idx, result, mask=mask)


@triton.jit
def _isin_kernel(X_IN, SET_IN, X_OUT, x_total,
                 X_BLOCK: tl.constexpr, N_SET: tl.constexpr):
    pid_x = tl.program_id(0)
    x_off = pid_x * X_BLOCK + tl.arange(0, X_BLOCK)
    x_mask = x_off < x_total
    x_vals = tl.load(X_IN + x_off, mask=x_mask, other=0.0)

    # Unrolled loop over set elements (N_SET is constexpr, so this fully unrolls)
    member = tl.zeros([X_BLOCK], dtype=tl.int32)
    for i in tl.static_range(N_SET):
        s_val = tl.load(SET_IN + i)
        eq = (x_vals == s_val).to(tl.int32)
        member = member | eq

    is_member_f = member.to(tl.float32)
    tl.store(X_OUT + x_off, is_member_f, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, isin_values, degree_values):
        super().__init__()
        self.input_shape = input_shape
        self.isin_values = nn.Parameter(torch.tensor(isin_values).to(torch.float32))
        self.degree_values = nn.Parameter(torch.tensor(degree_values).to(torch.float32))

    def forward(self, x):
        x_contig = x.contiguous()
        x_flat = x_contig.view(-1)
        x_total = x_flat.numel()

        set_vals = self.isin_values
        set_total = set_vals.numel()

        deg_vals = self.degree_values
        deg_total = deg_vals.numel()

        isin_out = torch.empty(x_total, dtype=torch.float32, device=x.device)
        rad_out = torch.empty(deg_total, dtype=torch.float32, device=x.device)

        X_BLOCK = 256
        grid_x = (triton.cdiv(x_total, X_BLOCK),)
        _isin_kernel[grid_x](x_flat, set_vals, isin_out, x_total,
                            X_BLOCK=X_BLOCK, N_SET=set_total)

        D_BLOCK = max(triton.next_power_of_2(deg_total), 2)
        grid_d = (triton.cdiv(deg_total, D_BLOCK),)
        _deg2rad_elementwise[grid_d](deg_vals, rad_out, deg_total, BLOCK_SIZE=D_BLOCK)

        return rad_out
