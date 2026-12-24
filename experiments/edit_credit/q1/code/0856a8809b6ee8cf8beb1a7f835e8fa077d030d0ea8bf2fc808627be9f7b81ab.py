import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lm_topk_fused(
    x_in, out_f32, N, k,
    KPAD: tl.constexpr, KS: tl.constexpr,
):
    r = tl.program_id(0)
    base = r * N
    kp = tl.arange(0, KS)
    selk = kp < k
    kk = tl.arange(0, KPAD)
    valid = kk < N
    xk = tl.load(x_in + base + kk, mask=valid, other=float("-inf"))
    xm = tl.max(xk, 0)
    e0 = tl.exp(xk - xm)
    e0s = tl.where(valid, e0, 0.0)
    s0 = tl.sum(e0s, 0)
    lm0 = xm + tl.log(s0)
    ls0 = xk - lm0
    curv = float("-inf")
    for t in tl.range(0, k):
        gt = (ls0 > curv) & valid
        pref = tl.cumsum(tl.where(gt, 1, 0), 0)
        first = gt & (pref == 1)
        jb = tl.max(tl.where(first, kk, 0), 0)
        sv = tl.sum(tl.where(valid & (kk == jb), ls0, 0.0), 0)
        selm = kp == t
        tl.store(out_f32 + r * k + kp, sv, mask=selm)
        curv = sv


class ModelNew(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = int(k)

    def forward(self, x):
        k = self.k
        nd = x.dim()
        M = int(x.shape[0])
        N = int(x.shape[1])
        tail = tuple(int(s) for s in x.shape[2:])
        assert nd >= 2 and 1 <= k <= N and N <= 1024
        KPAD = triton.next_power_of_2(N)
        KS = max(triton.next_power_of_2(k), 2)
        xp = x.float().reshape(M * N).contiguous()
        out = torch.empty((M * N, k), dtype=torch.float32, device=x.device)
        _lm_topk_fused[(M,)](xp, out, N, k, KPAD=KPAD, KS=KS, num_warps=1)
        return out.reshape(M, k, *tail)


if __name__ == "__main__":
    print("ModelNew loaded: fused NPU Triton log_softmax(dim1)+topk(k,dim1)")
