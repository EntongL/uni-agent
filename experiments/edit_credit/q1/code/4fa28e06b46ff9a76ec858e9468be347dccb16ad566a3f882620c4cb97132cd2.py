import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_avgpool1d_kernel(
    x_ptr,
    out_ptr,
    B, C, L, O,
    CT,  # number of c-tiles
    KS: tl.constexpr,
    ST: tl.constexpr,
    PD: tl.constexpr,
    CBLK: tl.constexpr,
    LBLK: tl.constexpr,
):
    pid_bc = tl.program_id(0)   # flat over B * CT
    pid_o = tl.program_id(1)

    pid_b = pid_bc // CT
    pid_c = pid_bc % CT

    cb = pid_c * CBLK + tl.arange(0, CBLK)
    ob = pid_o * LBLK + tl.arange(0, LBLK)

    ovalid = (ob < O) & (ob >= 0)
    cvalid = cb < C

    x_base = x_ptr + (pid_b * C + cb) * L
    out_base = out_ptr + (pid_b * C + cb) * O

    acc = tl.zeros((CBLK, LBLK), dtype=tl.float32)

    for k in tl.static_range(KS):
        vpos = (ob * ST + k - PD)
        inrange = (vpos >= 0) & (vpos < L) & ovalid
        ptrs = x_base[:, None] + vpos[None, :]
        loadmask = inrange[None, :] & cvalid[:, None]
        # clamp gather index so masked lanes still point in-bounds (avoid OOB addr)
        safe_vpos = tl.where(inrange, vpos, 0)
        safe_ptrs = x_base[:, None] + safe_vpos[None, :]
        vals = tl.load(safe_ptrs, mask=loadmask, other=0.0)
        r = tl.rsqrt(tl.abs(vals) + 1e-5)
        # padding positions contribute 0 (AvgPool pads AFTER rsqrt in reference)
        r = tl.where(inrange[None, :] & cvalid[:, None], r, 0.0)
        acc += r

    acc = acc / tl.cast(KS, tl.float32)

    storemask = cvalid[:, None] & ovalid[None, :]
    tl.store(out_base[:, None] + ob[None, :], acc, mask=storemask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int = 3, stride: int = 2, padding: int = 0):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, L = x.shape
        KS = self.kernel_size
        ST = self.stride
        PD = self.padding
        O = (L + 2 * PD - KS) // ST + 1
        out = torch.empty((B, C, O), device=x.device, dtype=x.dtype)

        CBLK = 16
        LBLK = 16
        CT = triton.cdiv(C, CBLK)
        OT = triton.cdiv(O, LBLK)
        grid = (B * CT, OT)
        _rsqrt_avgpool1d_kernel[grid](
            x, out,
            B, C, L, O,
            CT,
            KS=KS, ST=ST, PD=PD,
            CBLK=CBLK, LBLK=LBLK,
        )
        return out
