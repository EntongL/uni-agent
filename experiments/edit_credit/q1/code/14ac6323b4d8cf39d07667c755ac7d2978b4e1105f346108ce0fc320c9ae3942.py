import torch
import triton
import triton.language as tl


@triton.jit
def _std_div_row_kernel(Xp, Op,
                        K, M, Kp,
                        UNB,
                        BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    j = tl.arange(0, BLOCK_K)
    mask = j < K
    xrow = Xp + pid * K
    orow = Op + pid * K
    xrow += j
    orow += j
    xrow = tl.load(xrow, mask=mask, other=0.0)
    xm = xrow - (tl.sum(xrow, 0) / K)
    ss = tl.sum(xm * xm, 0)
    adj = K - 1 if UNB else K
    std = tl.sqrt(ss / adj)
    res = tl.fdiv(xrow, std)
    tl.store(orow, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = dim
        self.unbiased = unbiased

    def forward(self, x):
        x = x.contiguous()
        nd = x.ndim
        if nd <= 1:
            return torch.empty_like(x)
        dd = self.dim % nd
        K = int(x.shape[dd])
        M = int(x.numel() // K)
        if nd == 2:
            if dd == 1:
                A = x.view(M, K)
                outA = A.new_empty(A.shape)
                out = outA.view(x.shape)
            else:
                A = x.view(K, M).t().contiguous()
                outA = A.new_empty(A.shape)
                out = outA.view(M, K).view(x.shape)
        else:
            perm = [dd] + [i for i in range(nd) if i != dd]
            xT = x.permute(perm).contiguous()
            A = xT.view(K, M).t().contiguous()
            outA = A.new_empty(A.shape)
            out = outA.view(x.shape)
        Kp = triton.next_power_of_2(max(1, K))
        grid = (M,)
        _std_div_row_kernel[grid](A, outA, K, M, Kp, bool(self.unbiased),
                                  BLOCK_K=Kp)
        return out
