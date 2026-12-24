import torch
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(
    x_ptr,
    out_ptr,
):
    a = tl.load(x_ptr)
    b = tl.load(x_ptr + 1)
    c = tl.load(x_ptr + 2)
    d = tl.load(x_ptr + 3)
    # 0: raw c (expect NaN -> reported 0)
    r0 = c
    # 1: b!=b (expect 0.0)
    r1 = tl.where(b != b, 1.0, 0.0)
    # 2: c!=c (expect 1.0 if NaN detected by !=)
    r2 = tl.where(c != c, 1.0, 0.0)
    # 3: where(c!=c, 2.0, c) (expect 2.0)
    r3 = tl.where(c != c, 2.0, c)
    # 4: a+b (expect 3.0)
    r4 = a + b
    # 5: c+c (expect NaN -> 0)
    r5 = c + c
    # 6: c*0 (expect NaN -> 0)
    r6 = c * 0.0
    # 7: a-d (expect -3.0)
    r7 = a - d
    tl.store(out_ptr + 0, r0)
    tl.store(out_ptr + 1, r1)
    tl.store(out_ptr + 2, r2)
    tl.store(out_ptr + 3, r3)
    tl.store(out_ptr + 4, r4)
    tl.store(out_ptr + 5, r5)
    tl.store(out_ptr + 6, r6)
    tl.store(out_ptr + 7, r7)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty(8, dtype=x.dtype, device=x.device)
        _diag_kernel[(1,)](x, out)
        return out
