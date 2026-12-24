import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fwd(Xptr, Wptr, Bptr, Op, M, IN,
             BLOCK_M: tl.constexpr, BLOCK_IN: tl.constexpr, HALF: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_rows = rows < M
    cols = tl.arange(0, BLOCK_IN)
    xv = tl.load(Xptr + rows[:, None] * IN + cols[None, :], mask=mask_rows[:, None], other=0.0)
    xs = tl.sin(xv)
    oc = tl.arange(0, HALF)
    # W is [IN, IN], we need W.T for dot: [BLOCK_IN, HALF]
    # W.T[j, i] = W[i, j], so load W[oc, cols] and transpose
    wf = tl.load(Wptr + oc[None, :] * IN + cols[:, None])  # [BLOCK_IN, HALF]
    bf = tl.load(Bptr + oc)
    yf = tl.dot(xs, wf.to(xs.dtype)) + bf[None, :]
    ws = tl.load(Wptr + (HALF + oc[None, :]) * IN + cols[:, None])  # [BLOCK_IN, HALF]
    bs = tl.load(Bptr + HALF + oc)
    ys = tl.dot(xs, ws.to(xs.dtype)) + bs[None, :]
    result = yf * tl.sigmoid(ys)
    tl.store(Op + rows[:, None] * HALF + oc[None, :], result.to(Op.dtype.element_ty), mask=mask_rows[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.dense = nn.Linear(in_features, in_features)

    def forward(self, x):
        inp = x.to(torch.float32)
        half = self.in_features // 2
        out_shape = (inp.shape[0], half)
        out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)
        M, IN = inp.shape
        BLOCK_IN = IN
        BLOCK_M = 64
        grid = (triton.cdiv(M, BLOCK_M),)
        _glu_fwd[grid](inp, self.dense.weight, self.dense.bias, out, M, IN,
                       BLOCK_M=BLOCK_M, BLOCK_IN=BLOCK_IN, HALF=half, num_warps=4)
        return out
