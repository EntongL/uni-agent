import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_t_kernel(x1_ptr, x2_ptr, out_ptr,
                  D1, D2, B,
                  BM: tl.constexpr, BN: tl.constexpr, ROW_BLOCK: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_b = tl.program_id(1)
    r0 = pid_r * ROW_BLOCK
    b0 = pid_b * BN

    rr = r0 + tl.arange(0, ROW_BLOCK)
    bb = b0 + tl.arange(0, BN)

    in1 = rr < D1
    r2 = rr - D1
    in2 = (~in1) & (rr < D1 + D2)

    cmask = tl.where(in1, rr, r2)

    # load x1 tile [ROW_BLOCK, BN]
    x1v = tl.load(x1_ptr + bb[None, :] * D1 + cmask[:, None],
                  mask=in1[:, None] & (bb[None, :] < B), other=0.0)
    # load x2 tile
    x2v = tl.load(x2_ptr + bb[None, :] * D2 + r2[:, None],
                  mask=in2[:, None] & (bb[None, :] < B), other=0.0)

    val = tl.where(in1[:, None], x1v, x2v)

    # out layout: [r, b] contiguous, out[r*B + b]
    omask = (rr[:, None] < D1 + D2) & (bb[None, :] < B)
    tl.store(out_ptr + rr[:, None] * B + bb[None, :], val, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, cat_dim):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        if x1.dim() == 1:
            x1 = x1.unsqueeze(1)
            x2 = x2.unsqueeze(1)
            was_1d = True
        else:
            was_1d = False

        B, D1 = x1.shape
        D2 = x2.shape[1]
        R = D1 + D2
        dev = x1.device
        out = torch.empty((R, B), dtype=x1.dtype, device=dev)

        BM = 64
        BN = 32
        ROW_BLOCK = BM
        BNb = BN
        grid = (triton.cdiv(R, ROW_BLOCK), triton.cdiv(B, BNb))
        _cat_t_kernel[(grid)](x1, x2, out, D1, D2, B,
                              BM=BM, BN=BNb, ROW_BLOCK=ROW_BLOCK)
        return out


def _get_model(dim1, dim2, cat_dim, *inputs):
    pass
