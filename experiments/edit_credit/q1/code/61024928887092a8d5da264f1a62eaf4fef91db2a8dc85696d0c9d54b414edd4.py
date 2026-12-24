import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lppool1d_kernel(
    x_ptr,              # *f32, shape (B, C, L)
    out_ptr,            # *f32, shape (B, C, OL)
    B, C, L, OL,
    STRIDE,             # stride
    INV_P,              # 1.0 / p
    P,                  # p (power)
    KS: tl.constexpr,   # kernel_size (compile-time)
    BLOCK_C: tl.constexpr,
    BLOCK_OL: tl.constexpr,
    IS_P2: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_cblk = tl.program_id(1)
    pid_olblk = tl.program_id(2)

    c0 = pid_cblk * BLOCK_C
    ol0 = pid_olblk * BLOCK_OL

    c_off = c0 + tl.arange(0, BLOCK_C)
    ol_off = ol0 + tl.arange(0, BLOCK_OL)

    c_mask = c_off < C
    ol_mask = ol_off < OL

    # out[b,c,ol] = ( sum_{k=0}^{KS-1} |x[b,c,ol*STRIDE+k]|^P )^(1/P)
    acc = tl.zeros((BLOCK_C, BLOCK_OL), dtype=tl.float32)
    for k in tl.static_range(KS):
        in_idx = ol_off * STRIDE + k          # (BLOCK_OL,)
        base = pid_b * (C * L) + c_off[:, None] * L + in_idx[None, :]
        valid_in = (in_idx[None, :] < L) & c_mask[:, None]
        xv = tl.load(x_ptr + base, mask=valid_in, other=0.0)
        axv = tl.abs(xv)
        if IS_P2:
            acc += axv * axv
        else:
            acc += tl.exp2(P * tl.log2(axv + 1e-38))

    if IS_P2:
        res = tl.sqrt(acc)
    else:
        res = tl.exp2(INV_P * tl.log2(acc + 1e-38))

    out_base = pid_b * (C * OL) + c_off[:, None] * OL + ol_off[None, :]
    out_mask = c_mask[:, None] & ol_mask[None, :]
    tl.store(out_ptr + out_base, res, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, norm_type, kernel_size, stride):
        super().__init__()
        self.norm_type = int(norm_type)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)

    def forward(self, x):
        x = x.contiguous()
        B, C, L = x.shape
        KS = self.kernel_size
        STRIDE = self.stride
        OL = (L - KS) // STRIDE + 1
        out = torch.empty((B, C, OL), device=x.device, dtype=x.dtype)

        P = float(self.norm_type)
        INV_P = 1.0 / P
        IS_P2 = (self.norm_type == 2)

        BLOCK_C = 8
        BLOCK_OL = 32
        grid = (B, triton.cdiv(C, BLOCK_C), triton.cdiv(OL, BLOCK_OL))
        _lppool1d_kernel[grid](
            x, out, B, C, L, OL, STRIDE, INV_P, P,
            KS=KS, BLOCK_C=BLOCK_C, BLOCK_OL=BLOCK_OL, IS_P2=IS_P2,
        )
        return out
