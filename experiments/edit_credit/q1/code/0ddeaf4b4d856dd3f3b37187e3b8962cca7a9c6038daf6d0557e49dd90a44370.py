import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _lsp_softplus_kernel(
    Xp, Wp, LBp, BLp, OUTp,
    M, N, K, NB, HASLB,
    KP: tl.constexpr, NBP: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, KP)
    offs_b = tl.arange(0, NBP)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K
    mask_b = offs_b < NB
    mk2 = mask_m[:, None] & mask_k[None, :]
    nk2 = mask_n[:, None] & mask_k[None, :]

    x_ptrs = Xp + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = Wp + offs_n[:, None] * K + offs_k[None, :]
    xa = tl.load(x_ptrs, mask=mk2, other=0.0)
    wb = tl.load(w_ptrs, mask=nk2, other=0.0)

    prod3 = xa[:, None, :] * wb[None, :, :]
    acc = tl.sum(prod3, 2)

    blv = tl.load(BLp + offs_b, mask=mask_b, other=0.0)
    Ssc = tl.sum(blv, 0)

    if HASLB:
        lbv = tl.load(LBp + offs_n, mask=mask_n, other=0.0)
        acc = acc + lbv[None, :]

    rawval = acc + Ssc
    rpos = tl.maximum(rawval, 0.0)
    rabs = tl.abs(rawval)
    spout = rpos + tl.log(1.0 + tl.exp(-rabs))

    out_ptrs = OUTp + offs_m[:, None] * N + offs_n[None, :]
    omask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, spout, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_list, num_parameters):
        super(ModelNew, self).__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias_list = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(num_parameters)])
        self.bias_list.extend(bias_list)
        self._ifd = in_features
        self._ofd = out_features

    def forward(self, x):
        Kdim = int(self._ifd)
        Ndim = int(self._ofd)
        Mdim = int(x.shape[0])
        xc2d = x.reshape(Mdim, Kdim)

        blflat = torch.cat(tuple(self.bias_list)).reshape(-1).to(x.dtype).contiguous()
        NBtot = int(blflat.numel())

        Wt = self.linear.weight
        HASLBin = 1 if (self.linear.bias is not None) else 0
        LBt = self.linear.bias if HASLBin else Wt

        outbuf = torch.empty((Mdim, Ndim), device=x.device, dtype=x.dtype)

        BMc = int(triton.next_power_of_2(Mdim))
        BNc = int(triton.next_power_of_2(Ndim))
        KPc = int(triton.next_power_of_2(Kdim))
        NBPc = int(triton.next_power_of_2(NBtot))

        gridc = (int(triton.cdiv(Mdim, BMc)), int(triton.cdiv(Ndim, BNc)))
        _lsp_softplus_kernel[gridc](
            xc2d, Wt, LBt, blflat, outbuf,
            Mdim, Ndim, Kdim, NBtot, HASLBin,
            KP=KPc, NBP=NBPc,
            BM=BMc, BN=BNc,
        )
        return outbuf


def get_inputs():
    return [torch.randn(16, 4)]


def get_init_inputs():
    import torch.nn as _nn
    return [4, 2, [_nn.Parameter(torch.randn(1)) for _ in range(4)], 3]
