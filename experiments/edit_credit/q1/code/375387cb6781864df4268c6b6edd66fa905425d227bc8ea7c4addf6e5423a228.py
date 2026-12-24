import torch
import triton
import triton.language as tl


@triton.jit
def _clip_reduce_last_kernel(
    XPtr, OPtr,
    stride_xm, stride_xn,
    R, count_f,
    clip_hi,
    RBLOCK: tl.constexpr,
):
    base = tl.program_id(0).to(tl.int64) * stride_xm
    offs_r = tl.arange(0, RBLOCK)
    rmask = offs_r < R
    xr = tl.load(XPtr + base + offs_r * stride_xn, mask=rmask, other=0.0)
    xr = tl.clamp(xr, 0.0, clip_hi)
    tl.store(OPtr + base, tl.sum(xr, 0) * count_f)


class ModelNew(torch.nn.Module):
    def __init__(self, clip_value, mean_value):
        super().__init__()
        self.clip_value = clip_value
        self.mean_value = mean_value

    def forward(self, x):
        cd = x.dtype
        fv = x.float()
        rdim = self.mean_value
        rd = rdim if rdim >= 0 else fv.dim() + rdim
        mv = fv.movedim(rd, fv.dim() - 1).contiguous()
        rdsize = int(mv.shape[-1])
        nrow = int(fv.numel() // rdsize)
        rblk = triton.next_power_of_2(rdsize)
        om = mv.stride(-2)
        on = mv.stride(-1)
        outp = torch.empty((nrow,), device=x.device, dtype=cd)
        _clip_reduce_last_kernel[(nrow,)](mv, outp, om, on, rdsize, (1.0 / float(rdsize)),
                                           float(self.clip_value), RBLOCK=rblk)
        return outp.to(cd).view(int(fv.numel() // rdsize))
