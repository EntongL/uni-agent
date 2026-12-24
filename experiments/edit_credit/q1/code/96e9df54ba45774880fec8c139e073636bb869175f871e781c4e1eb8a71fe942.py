import torch
import triton
import triton.language as tl


@triton.jit
def _fused_topk_stack(Xptr, Op, Mt, Nt,
                      KK: tl.constexpr, BN: tl.constexpr):
    rI = tl.program_id(0)
    cV = tl.arange(0, BN)
    vM = cV < Nt
    nI = -1e38
    xR = tl.load(Xptr + rI * Nt + cV, mask=vM, other=nI)
    wC = xR
    cF = cV
    sO = Mt * KK
    for sP in tl.static_range(KK):
        pV = tl.max(wC)
        eP = (wC == pV) & vM
        rC = tl.where(eP, cF, nI)
        wI = tl.max(rC)
        tl.store(Op + rI * KK + sP, pV)
        tl.store(Op + sO + rI * KK + sP, wI.to(Op.dtype.element_ty))
        sM = (cF != wI) & vM
        wC = tl.where(sM, wC, nI)


class ModelNew(torch.nn.Module):
    def __init__(self, k):
        super(ModelNew, self).__init__()
        self.k = k

    def forward(self, x):
        M, N = x.shape
        K = self.k
        _dt = x.dtype
        _o = torch.empty((2, M, K), dtype=_dt, device=x.device)
        _bn = triton.next_power_of_2(N)
        _fused_topk_stack[(M,)](x, _o, M, N, KK=K, BN=_bn)
        return _o
