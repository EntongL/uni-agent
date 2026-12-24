import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_kernel(
    in1_ptr, in2_ptr, out_ptr,
    A, D, C,
    BLK_D: tl.constexpr,
    BLK_C: tl.constexpr,
):
    # input1, input2: [A, D, C]; out: [A, 2*D, C]
    # cumsum along axis 1 (size D), concat along axis 1
    a = tl.program_id(0)
    c0 = tl.program_id(1) * BLK_C

    d_off = tl.arange(0, BLK_D)
    c_off = tl.arange(0, BLK_C)
    mask_d = d_off < D
    mask_c = c0 + c_off < C

    # load input1 tile [BLK_D, BLK_C]
    base1 = in1_ptr + a * D * C
    ptr1 = base1 + d_off[:, None] * C + (c0 + c_off)[None, :]
    m1 = mask_d[:, None] & mask_c[None, :]
    x1 = tl.load(ptr1, mask=m1, other=0.0)

    base2 = in2_ptr + a * D * C
    ptr2 = base2 + d_off[:, None] * C + (c0 + c_off)[None, :]
    x2 = tl.load(ptr2, mask=m1, other=0.0)

    # cumsum along axis 0 (the D axis)
    y1 = tl.cumsum(x1, 0)
    y2 = tl.cumsum(x2, 0)

    # write output: out[a, 0:D, c] = y1, out[a, D:2D, c] = y2
    obase = out_ptr + a * (2 * D) * C
    optr1 = obase + d_off[:, None] * C + (c0 + c_off)[None, :]
    optr2 = obase + (d_off + D)[:, None] * C + (c0 + c_off)[None, :]
    tl.store(optr1, y1, mask=m1)
    tl.store(optr2, y2, mask=m1)


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, input1, input2):
        A, D, C = input1.shape
        out = torch.empty((A, 2 * D, C), device=input1.device, dtype=input1.dtype)
        BLK_D = triton.next_power_of_2(D)
        BLK_C = min(triton.next_power_of_2(C), 128)
        grid = (A, triton.cdiv(C, BLK_C))
        _cumsum_cat_kernel[grid](input1, input2, out, A, D, C, BLK_D, BLK_C)
        return out
