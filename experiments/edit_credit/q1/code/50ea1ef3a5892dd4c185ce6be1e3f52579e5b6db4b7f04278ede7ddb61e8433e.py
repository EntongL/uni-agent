import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mlp_fused_kernel(
    X_ptr, W1_ptr, B1_ptr, W2_ptr, B2_ptr, C_ptr,
    M, H, I, O,
    stride_xm, stride_xi,
    stride_w1h, stride_w1i,
    stride_w2o, stride_w2h,
    stride_cm, stride_co,
    BM: tl.constexpr, BN: tl.constexpr, BI: tl.constexpr, BH: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_i = tl.arange(0, BI)
    offs_h = tl.arange(0, BH)

    x_ptrs = X_ptr + offs_m[:, None] * stride_xm + offs_i[None, :] * stride_xi
    w1_ptrs = W1_ptr + offs_h[None, :] * stride_w1h + offs_i[:, None] * stride_w1i

    # h[m, h] = sum_i x[m, i] * w1[h, i] + b1[h]   (fp32 accumulation)
    h_acc = tl.zeros((BM, BH), dtype=tl.float32)
    for _ in range(0, I, BI):
        x = tl.load(x_ptrs)
        w1 = tl.load(w1_ptrs)
        h_acc = tl.dot(x, w1, h_acc)
        x_ptrs += BI * stride_xi
        w1_ptrs += BI * stride_w1i
    b1 = tl.load(B1_ptr + offs_h).to(tl.float32)
    h_acc = h_acc + b1[None, :]

    # out[m, o] = sum_h h[m, h] * w2[o, h] + b2[o]  (fp32 accumulation)
    w2_ptrs = W2_ptr + offs_n[None, :] * stride_w2o + offs_h[:, None] * stride_w2h
    o_acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, H, BH):
        h = h_acc.to(W2_ptr.dtype.element_ty)
        w2 = tl.load(w2_ptrs)
        o_acc = tl.dot(h, w2, o_acc)
        w2_ptrs += BH * stride_w2h
    b2 = tl.load(B2_ptr + offs_n).to(tl.float32)
    o_acc = o_acc + b2[None, :]

    c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_co
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < O)
    tl.store(c_ptrs, o_acc.to(C_ptr.dtype.element_ty), mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))

    def forward(self, x):
        M, I = x.shape
        H = self.weight1.shape[0]
        O = self.weight2.shape[0]
        out = torch.empty((M, O), device=x.device, dtype=x.dtype)
        BM, BN, BI, BH = 64, 64, 32, 32
        grid = (triton.cdiv(M, BM), triton.cdiv(O, BN))
        _mlp_fused_kernel[grid](
            x, self.weight1, self.bias1, self.weight2, self.bias2, out,
            M, H, I, O,
            x.stride(0), x.stride(1),
            self.weight1.stride(0), self.weight1.stride(1),
            self.weight2.stride(0), self.weight2.stride(1),
            out.stride(0), out.stride(1),
            BM=BM, BN=BN, BI=BI, BH=BH,
        )
        return out
