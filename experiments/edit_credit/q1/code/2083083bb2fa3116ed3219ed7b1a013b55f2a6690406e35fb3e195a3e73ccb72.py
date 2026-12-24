import torch
import triton
import triton.language as tl


@triton.jit
def _mni_l1151_fbody_t2_kern(
    aXfP_,
    aYfP_,
    cOfP_,
    iNEl_,
    iBLSZC_: tl.constexpr,
):
    iPG0_ = tl.program_id(0)
    iOF0_ = iPG0_ * iBLSZC_
    iRLV_ = tl.arange(0, iBLSZC_)
    iGLA_ = iOF0_ + iRLV_
    iMKC_ = iGLA_ < iNEl_
    iXLD_ = tl.load(aXfP_ + iGLA_, mask=iMKC_, other=0.0)
    iYLD_ = tl.load(aYfP_ + iGLA_, mask=iMKC_, other=0.0)
    iEQB_ = (iXLD_ == iYLD_)
    iOFV_ = tl.where(iEQB_, 1.0, 0.0)
    tl.store(cOfP_ + iGLA_, iOFV_, mask=iMKC_)


class ModelNew(torch.nn.Module):
    def __init__(self, _l1151_finit_thr):
        super().__init__()

    def forward(self, aXfT_, aYfT_):
        aXc_ = aXfT_.contiguous()
        aYc_ = aYfT_.contiguous()
        cOc_ = torch.empty(aXc_.shape, dtype=torch.float32, device=aXc_.device)
        iNEl_ = aXc_.numel()
        if iNEl_ == 0:
            return cOc_
        iBLSZC_ = 1024
        iNPRG_ = (iNEl_ + iBLSZC_ - 1) // iBLSZC_
        _mni_l1151_fbody_t2_kern[(iNPRG_,)](aXc_, aYc_, cOc_, iNEl_, iBLSZC_=iBLSZC_)
        return cOc_
