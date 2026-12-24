import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_avgpool1d_kernel(
    x_ptr,
    out_ptr,
    B, C, L, O,
    ks, st, pd,
    CBLK: tl.constexpr,
    LBLK: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_o = tl.program_id(2)
    pid_b = tl.program_id(3)

    cbase = pid_c * CBLK
    obase = pid_o * LBLK

    cb = cbase + tl.arange(0, CBLK)
    ob = obase + tl.arange(0, LBLK)

    ovalid = (ob < O) & (ob >= 0)
    cvalid = cb < C

    # gather base pointer for this (b, c, virtual_start)
    x_base = x_ptr + (pid_b * C + cb) * L
    out_base = out_ptr + (pid_b * C + cb) * O

    # output tile is (CBLK, LBLK); for each output j accumulate over k
    acc = tl.zeros((CBLK, LBLK), dtype=tl.float32)

    for k in tl.static_range(ks):
        vcol = (obase + tl.arange(0, LBLK)) * st + k - pd
        # per (k, o) gather column
        colv = vcol + k * 0  # ensure vector
        # recompute virtual position for each o element
        vpos = (ob * st + k - pd)
        # vpos is (LBLK,)
        # load for each c in tile: value[c, o] = x[b, c, vpos[o]] if valid
        # build mask (CBLK, LBLK)
        # cvalid (CBLK,), ovalid (LBLK,), inrange (LBLK,)
        inrange = (vpos >= 0) & (vpos < L) & ovalid
        # gather pointer: for each (c, o) -> x_base[c, :] + vpos[o]
        # x_base is pointer; x_base[:, None] + vpos[None, :] broadcast
        # x_base has shape (CBLK,) pointing at row start (b,c,0). Add vpos[None,:]
        ptrs = x_base[:, None] + vpos[None, :]
        loadmask = inrange[None, :] & cvalid[:, None]
        vals = tl.load(ptrs, mask=loadmask, other=0.0)
        # rsqrt(abs(v)+eps)
        vals = tl.rsqrt(tl.abs(vals) + 1e-5)
        acc += vals

    # divide by kernel_size
    acc = acc / tl.cast(ks, tl.float32)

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
        ks = self.kernel_size
        st = self.stride
        pd = self.padding
        O = (L + 2 * pd - ks) // st + 1
        out = torch.empty((B, C, O), device=x.device, dtype=x.dtype)

        CBLK = 16
        LBLK = 16
        grid = (
            triton.cdiv(L, LBLK),
            triton.cdiv(C, CBLK),
            triton.cdiv(O, LBLK),
            B,
        )
        _rsqrt_avgpool1d_kernel[grid](
            x, out,
            B, C, L, O,
            ks, st, pd,
            CBLK=CBLK, LBLK=LBLK,
        )
        return out
