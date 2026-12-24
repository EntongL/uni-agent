import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triton_softmax_d1(Xp, Op, nM, nN, BM: tl.constexpr, BN: tl.constexpr):
    iM = tl.program_id(0)
    rM = iM * BM + tl.arange(0, BM)
    rN = tl.arange(0, BN)
    vMok = rM < nM
    vNok = rN < nN
    v2ok = vMok[:, None] & vNok[None, :]
    base = rM[:, None] * nN + rN[None, :]
    loaded = tl.load(Xp + base, mask=v2ok, other=float('-inf'))
    rowMax = tl.max(loaded, 1)
    shifted = loaded - rowMax[:, None]
    exponentiated = tl.exp(shifted)
    safeExp = tl.where(vNok[None, :], exponentiated, 0.)
    rowSum = tl.sum(safeExp, 1)
    denom = tl.maximum(rowSum, 1e-38)
    softmaxOut = exponentiated / denom[:, None]
    finalOut = tl.where(v2ok, softmaxOut, 0.)
    tl.store(Op + base, finalOut, mask=v2ok)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, tensorIn: torch.Tensor) -> torch.Tensor:
        detachedView = tensorIn.detach()
        dim0_size = detachedView.size(0)
        dim1_size = detachedView.size(1)
        srcContig = detachedView.contiguous()
        allocDst = torch.empty((dim0_size, dim1_size), device=srcContig.device, dtype=srcContig.dtype)
        BN_pow2 = triton.next_power_of_2(dim1_size)
        BM_choose = 32
        gridM = triton.cdiv(dim0_size, BM_choose)
        _triton_softmax_d1[(gridM,)](
            srcContig, allocDst,
            dim0_size, dim1_size,
            BM=BM_choose, BN=BN_pow2,
            num_warps=4,
        )
        return allocDst
