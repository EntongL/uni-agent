import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_dim2(in1_ptr, in2_ptr, out_ptr, C, BLK_C: tl.constexpr):
    # input1, input2: [A, B, C]; cumsum along axis 2, concat along axis 2
    # out: [A, B, 2*C]
    row = tl.program_id(0)
    c_off = tl.arange(0, BLK_C)
    mask = c_off < C
    x1 = tl.load(in1_ptr + row * C + c_off, mask=mask, other=0.0)
    y1 = tl.cumsum(x1, 0)
    tl.store(out_ptr + row * (2 * C) + c_off, y1, mask=mask)
    x2 = tl.load(in2_ptr + row * C + c_off, mask=mask, other=0.0)
    y2 = tl.cumsum(x2, 0)
    tl.store(out_ptr + row * (2 * C) + C + c_off, y2, mask=mask)


@triton.jit
def _cumsum_cat_dim1(in1_ptr, in2_ptr, out_ptr, B, C, BLK_B: tl.constexpr, BLK_C: tl.constexpr):
    # input1, input2: [A, B, C]; cumsum along axis 1, concat along axis 1
    # out: [A, 2*B, C]
    a = tl.program_id(0)
    c0 = tl.program_id(1) * BLK_C
    b_off = tl.arange(0, BLK_B)
    c_off = tl.arange(0, BLK_C)
    mask = (b_off < B)[:, None] & (c0 + c_off < C)[None, :]
    x1 = tl.load(in1_ptr + a * B * C + b_off[:, None] * C + (c0 + c_off)[None, :], mask=mask, other=0.0)
    tl.store(out_ptr + a * (2 * B) * C + b_off[:, None] * C + (c0 + c_off)[None, :], tl.cumsum(x1, 0), mask=mask)
    x2 = tl.load(in2_ptr + a * B * C + b_off[:, None] * C + (c0 + c_off)[None, :], mask=mask, other=0.0)
    tl.store(out_ptr + a * (2 * B) * C + (b_off + B)[:, None] * C + (c0 + c_off)[None, :], tl.cumsum(x2, 0), mask=mask)


@triton.jit
def _cumsum_cat_dim0(in1_ptr, in2_ptr, out_ptr, A, BC, BLK_A: tl.constexpr, BLK_BC: tl.constexpr):
    # input1, input2: [A, B, C]; cumsum along axis 0, concat along axis 0
    # out: [2*A, B, C]
    bc0 = tl.program_id(0) * BLK_BC
    bc_off = tl.arange(0, BLK_BC)
    mask_bc = bc0 + bc_off < BC
    a_off = tl.arange(0, BLK_A)
    # load full A rows for this bc tile
    ptr1 = in1_ptr + a_off * BC + (bc0 + bc_off)
    m = (a_off < A)[:, None] & mask_bc[None, :]
    x1 = tl.load(ptr1, mask=m, other=0.0)
    y1 = tl.cumsum(x1, 0)
    tl.store(out_ptr + a_off * BC + (bc0 + bc_off), y1, mask=m)
    x2 = tl.load(in2_ptr + a_off * BC + (bc0 + bc_off), mask=m, other=0.0)
    tl.store(out_ptr + (a_off + A) * BC + (bc0 + bc_off), tl.cumsum(x2, 0), mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, input1, input2):
        A, B, C = input1.shape
        dim = self.dim
        if dim == 2:
            out = torch.empty((A, B, 2 * C), device=input1.device, dtype=input1.dtype)
            BLK_C = triton.next_power_of_2(C)
            grid = (A * B,)
            _cumsum_cat_dim2[grid](input1, input2, out, C, BLK_C)
        elif dim == 1:
            out = torch.empty((A, 2 * B, C), device=input1.device, dtype=input1.dtype)
            BLK_B = triton.next_power_of_2(B)
            BLK_C = min(triton.next_power_of_2(C), 128)
            grid = (A, triton.cdiv(C, BLK_C))
            _cumsum_cat_dim1[grid](input1, input2, out, B, C, BLK_B, BLK_C)
        else:
            BC = B * C
            out = torch.empty((2 * A, B, C), device=input1.device, dtype=input1.dtype)
            BLK_A = triton.next_power_of_2(A)
            BLK_BC = min(triton.next_power_of_2(BC), 4096)
            grid = (triton.cdiv(BC, BLK_BC),)
            _cumsum_cat_dim0[grid](input1, input2, out, A, BC, BLK_A, BLK_BC)
        return out
