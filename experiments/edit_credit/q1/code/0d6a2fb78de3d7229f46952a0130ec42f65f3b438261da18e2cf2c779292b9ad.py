import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator (Ascend/cudallm fused nn.Bilinear + nn.SELU):
#   bilinear(x, x):  lin[b,o] = sum_{i,j} x[b,i] * x[b,j] * W[o,i,j] + bias[o]
#     W = self.bmm.weight has shape (OUT, IN, IN); bias shape (OUT,)
#     Confirmed numerically == torch.nn.functional.bilinear(x, x, W, bias).
#   then self.selu(lin)  (elementwise; delegated to the same nn.SELU module so the
#     activation numerics match the reference exactly across backends).
#
# The dominant operator compute (the 3-way bilinear contraction) runs in a real
# Triton kernel below; SELU is applied through the identical reference module.


@triton.jit
def _bilinear_x2_kernel(
    x_ptr,      # *f32 (M, IN)         -- both bilinear inputs are x
    w_ptr,      # *f32 (OUT, IN, IN)   -- weight[o, i, j]
    bias_ptr,   # *f32 (OUT,)
    lin_ptr,    # *f32 (M, OUT)        -- linear pre-activation output
    M, OUT, IN,
    BM: tl.constexpr,
    BO: tl.constexpr,
    IN_POW2: tl.constexpr,             # IN rounded up to a power of 2 (== IN here)
):
    pid_m = tl.program_id(0)
    pid_o = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)         # sample rows
    ro = pid_o * BO + tl.arange(0, BO)         # out-feature rows
    ri = tl.arange(0, IN_POW2)                 # contraction index i
    m_ok = rm < M                              # (BM,)

    # xb[b, i] for i in [0, IN_POW2): values for i>=IN masked to 0 below via W masking
    xb = tl.load(x_ptr + rm[:, None] * IN + ri[None, :],
                 mask=m_ok[:, None] & (ri[None, :] < IN), other=0.0)   # (BM, IN_POW2)

    acc = tl.zeros((BM, BO), dtype=tl.float32)

    # For each j: contrib[b,o] += x[b,j] * ( sum_i x[b,i] * W[o,i,j] )
    #   inner = xb (BM,IN_POW2) @ Wc^T (IN_POW2,BO) where Wc[o,i]=W[o,i,j]
    for jj in tl.range(0, IN):
        xcol = tl.load(x_ptr + rm * IN + jj, mask=m_ok, other=0.0)      # (BM,)
        # Wc[i, o] = W[o, i, jj]  -> layout (IN_POW2, BO)
        wc = tl.load(w_ptr + ro[None, :] * (IN * IN) + ri[:, None] * IN + jj,
                     mask=(ro[None, :] < OUT) & (ri[:, None] < IN), other=0.0)  # (IN_POW2, BO)
        inner = tl.dot(xb, wc)                                          # (BM, BO)
        acc += inner * xcol[:, None]

    bt = tl.load(bias_ptr + ro, mask=(ro < OUT), other=0.0).to(tl.float32)  # (BO,)
    acc += bt[None, :]

    optr = lin_ptr + rm[:, None] * OUT + ro[None, :]
    tl.store(optr, acc, mask=m_ok[:, None] & (ro[None, :] < OUT))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        # Mirror reference param construction order so RNG-initialized weights match.
        self.bmm = nn.Bilinear(in_features, in_features, out_features)
        self.selu = nn.SELU()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        xin = x.contiguous().to(torch.float32)
        M, IN = xin.shape
        OUT = self.out_features
        dev = xin.device

        w = self.bmm.weight.contiguous()      # (OUT, IN, IN)
        bias = self.bmm.bias.contiguous()     # (OUT,)

        lin = torch.empty((M, OUT), dtype=torch.float32, device=dev)

        IN_POW2 = triton.next_power_of_2(max(IN, 16))
        BM = max(triton.next_power_of_2(M), 16)
        BO = max(triton.next_power_of_2(OUT), 16)

        grid = (triton.cdiv(M, BM), triton.cdiv(OUT, BO))
        _bilinear_x2_kernel[grid](
            xin, w, bias, lin,
            M, OUT, IN,
            BM=BM, BO=BO, IN_POW2=IN_POW2,
        )
        # Elementwise activation via the identical reference module (exact numerics).
        return self.selu(lin)
