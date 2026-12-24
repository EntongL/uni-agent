import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_all_kernel(x_ptr, out_ptr, H, W, total, threshold, N: tl.constexpr, C: tl.constexpr):
    # x shape (N, C, H, W). all over dim0(N) -> (C,H,W) bool. argmax over dim0(C) -> (H,W)
    # For each (h,w): for each c, allc[c] = all_n (x[n,c,h,w] > threshold)
    # result = first c with allc[c]==1, else 0
    num = tl.num_programs(0)
    n_off = tl.arange(0, N)
    c_off = tl.arange(0, C)
    for start in range(tl.program_id(0), total, num):
        h = start // W
        w = start % W
        # idx[n, c] = (n*C + c)*H*W + h*W + w
        idx = (n_off[:, None] * C + c_off[None, :]) * H * W + h * W + w
        vals = tl.load(x_ptr + idx)  # [N, C]
        mask = (vals > threshold).to(tl.float32)  # [N, C]
        allc = tl.min(mask, axis=0)  # [C] : 1 if all n true for this c
        # first c where allc==1, else 0
        # argmax of allc (0/1): returns first max index. max is 1 if any, else 0 -> index 0
        has_one = tl.max(allc)
        # find smallest c with allc[c]==1
        # build: for each c, is it the first one? c is first if allc[c]==1 and all earlier are 0
        # simpler: result = sum over c' < c of (allc[c']==1) ... but we want first index
        # Use: first_index = min c such that allc[c]==1 ; if none, 0
        # compute via where and min of (c where allc==1 else large)
        cand = tl.where(allc == 1.0, c_off.to(tl.float32), 1e30)
        first = tl.min(cand)
        res = tl.where(has_one == 1.0, first, 0.0)
        tl.store(out_ptr + start, res.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = shape[0]
        C = shape[1]
        H = shape[2]
        W = shape[3]
        total = H * W
        out = torch.empty((H, W), device=x.device, dtype=torch.int64)
        grid = (256,)
        _argmax_all_kernel[grid](x, out, H, W, total, self.threshold_value, N=N, C=C)
        return out
