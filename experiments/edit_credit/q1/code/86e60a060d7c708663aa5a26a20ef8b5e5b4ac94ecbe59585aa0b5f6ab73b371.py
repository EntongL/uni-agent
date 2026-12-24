import torch
import triton
import triton.language as tl


@triton.jit
def _clip_mean_2d_kernel(
    XPtr, OutPtr,
    M, N,                       # X is (M, N) contiguous
    REDUCE_LAST,                # True: reduce dim1 -> out (M,); False: reduce dim0 -> out (N,)
    clip_hi,
    BLK_IN: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLK_IN)

    if REDUCE_LAST:
        # one program per row pid in [0, M); accumulate over columns [0, N)
        base = XPtr + pid.to(tl.int64) * N
        acc = tl.zeros((BLK_IN,), dtype=XPtr.dtype.element_ty)
        wgt = tl.zeros((BLK_IN,), dtype=XPtr.dtype.element_ty)
        for c0 in tl.range(0, N, BLK_IN):
            col = c0 + offs
            msk = col < N
            x = tl.load(base + col, mask=msk, other=0.0)
            xc = tl.minimum(tl.maximum(x, 0.0), clip_hi.to(x.dtype))
            acc += tl.where(msk, xc, 0.0)
            wgt += tl.where(msk, 1.0, 0.0)
        num = tl.sum(wgt, axis=0).to(acc.dtype)
        val = tl.sum(acc, axis=0) / num
        tl.store(OutPtr + pid, val)
    else:
        # one program per column pid in [0, N); accumulate over rows [0, M) strided by N
        acc = tl.zeros((BLK_IN,), dtype=XPtr.dtype.element_ty)
        wgt = tl.zeros((BLK_IN,), dtype=XPtr.dtype.element_ty)
        for r0 in tl.range(0, M, BLK_IN):
            row = r0 + offs
            msk = row < M
            x = tl.load(XPtr + row.to(tl.int64) * N + pid, mask=msk, other=0.0)
            xc = tl.minimum(tl.maximum(x, 0.0), clip_hi.to(x.dtype))
            acc += tl.where(msk, xc, 0.0)
            wgt += tl.where(msk, 1.0, 0.0)
        num = tl.sum(wgt, axis=0).to(acc.dtype)
        val = tl.sum(acc, axis=0) / num
        tl.store(OutPtr + pid, val)


class ModelNew(torch.nn.Module):
    def __init__(self, clip_value, mean_value):
        super().__init__()
        self.clip_value = clip_value
        self.mean_value = mean_value

    def forward(self, x):
        reduce_last = (int(self.mean_value) == 1)
        M = x.shape[0]
        N = x.shape[1]
        xp = x.contiguous()
        if reduce_last:
            out = torch.empty((M,), device=x.device, dtype=x.dtype)
            grid = (M,)
        else:
            out = torch.empty((N,), device=x.device, dtype=x.dtype)
            grid = (N,)
        BLK_IN = 128
        _clip_mean_2d_kernel[grid](
            xp, out, M, N, reduce_last, float(self.clip_value),
            BLK_IN=BLK_IN,
        )
        return out
