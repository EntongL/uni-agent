import torch
import torch.nn as nn
import triton
import triton.language as tl


def _fp_dtype_for(pytorch_dtype):
    if pytorch_dtype in (torch.float16, torch.bfloat16):
        return tl.float16
    return tl.float32


@triton.jit
def _sign_mm_dot_bcast(
    x_p, w_p, b_p, out_p, N,
    BLOCK: tl.constexpr, ACC_T, SIGN_T, OUT_T,
):
    offs = tl.arange(0, BLOCK)
    m = offs < N
    x = tl.load(x_p + offs, mask=m, other=0).to(ACC_T)
    wv = tl.load(w_p + offs, mask=m, other=0).to(SIGN_T)
    bv = tl.load(b_p + offs, mask=m, other=0).to(SIGN_T)
    prod = (x * wv.to(ACC_T)).to(SIGN_T)
    dotv = tl.sum(prod).to(OUT_T)
    bcastv = tl.broadcast_to(dotv, (BLOCK,))
    res = (bv.to(OUT_T) + bcastv).to(OUT_T)
    tl.store(out_p + offs, res, mask=m)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = int(input_size)
        N = self.input_size
        self._w = torch.empty(N, dtype=torch.float32, requires_grad=False)
        self._b = torch.empty(N, dtype=torch.float32, requires_grad=False)
        self.register_buffer("_w", self._w)
        self.register_buffer("_b", self._b)

    def forward(self, x, _w_sig=None, _b_sig=None):
        N = self.input_size
        BLOCK = max(triton.next_power_of_2(int(N)), 16)
        x2 = x.reshape(-1)
        Nt = int(x2.numel())
        out = torch.empty((Nt,), device=x2.device, dtype=x2.dtype)
        acc_fp = tl.float32
        sign_fp = tl.float16
        out_fp = _fp_dtype_for(x2.dtype)
        _sign_mm_dot_bcast[(1,)](
            x2, self._w, self._b, out, Nt,
            BLOCK=BLOCK, ACC_T=acc_fp, SIGN_T=sign_fp, OUT_T=out_fp,
        )
        return out
