import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_topk_kernel(
    Xp, OUTp,
    B, C, H, W,
    K,
    BLK_C: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    off = ((pid_b * C + pid_c) * H + pid_h) * W + pid_w
    Xoff = off
    Xb = Xp + Xoff
    OUToff = (pid_b * C + pid_c) * H * W
    OUTb = OUTp + OUToff

    cc = tl.arange(0, BLK_C)
    cmask = cc < C
    x = tl.load(Xb + cc * H * W, mask=cmask, other=float("-inf"))

    rmax = tl.max(x, 0)
    ex = tl.exp(x - rmax)
    esum = tl.sum(tl.where(cmask, ex, 0.0), 0)
    lse = rmax + tl.log(esum)

    out = x - lse
    out = tl.where(cmask, out, float("-inf"))

    for kk in tl.range(0, K):
        mx = tl.max(out, 0)
        eq = (out == mx)
        eqc = tl.where(cmask, eq, False)
        anyeq = tl.max(tl.where(eqc, 1, 0).to(tl.int32), 0)
        if anyeq == 0:
            break
        mn = tl.min(tl.where(eqc, cc, BLK_C), 0)
        tl.store(OUTb + kk * H * W, mx)
        out = tl.where(cc == mn, float("-inf"), out)


class ModelNew(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        xf = x.contiguous().float()
        B, C, H, W = xf.shape
        k = int(self.k)
        kc = k if k > 0 else 1
        BLK_C = max(16, triton.next_power_of_2(C))
        out = torch.empty((B, kc, H, W), device=x.device, dtype=x.dtype)
        _logsoftmax_topk_kernel[(C, B, H, W)](
            xf, out, B, C, H, W, kc, BLK_C=BLK_C,
        )
        return out


if __name__ == "__main__":
    _t = torch.randn(16, 10, 1, 1)
    _m = ModelNew(5).npu() if hasattr(ModelNew(5), "npu") else ModelNew(5)
    _got = _m(_t)
    _ref = Model(5)(_t) if "Model" in globals() else None
    if _ref is not None:
        print("max abs diff", float(((_got - _ref.float()).abs()).max()))
        print("got[0]", _got[0].flatten().tolist())
        print("ref[0]", _ref[0].flatten().tolist())
