import torch
import triton
import triton.language as tl


@triton.jit
def _pad1d_cos_kernel(X, OUT, L, Lout, PAD_L, PV):
    b = tl.program_id(0)
    col = tl.program_id(1)
    # col in [0, Lout)
    src = col - PAD_L
    # inside = this output column is a real input column (src in [0, L))
    inside = (src >= 0) & (src < L)
    # real value via masked load (literal other=0.0); pad never touches col0
    val = tl.load(X + b * L + src, mask=inside, other=0.0)
    # xval: real column -> its value ; pad column -> PV (runtime float)
    xval = tl.where(inside, val, PV)
    tl.store(OUT + b * Lout + col, tl.cos(xval))


class ModelNew(torch.nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        try:
            pad_l, pad_r = (int(v) for v in padding_size)
        except Exception:
            pad_l, pad_r = 0, 0
        self.pad_l = pad_l
        self.pad_r = pad_r
        self.padding_value = float(padding_value)

    def forward(self, x):
        x = x.contiguous()
        B, L = x.shape
        Lout = L + self.pad_l + self.pad_r
        out = torch.empty((B, Lout), dtype=x.dtype, device=x.device)
        grid = (B, Lout)
        _pad1d_cos_kernel[grid](x, out, L, Lout, self.pad_l, self.padding_value)
        return out
