import torch
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    x_ptr, w1_ptr, b1_ptr, w2t_ptr, b2_ptr, h_ptr, out_ptr,
    M, H, O,
    stride_xm, stride_xk,
    stride_w1n, stride_w1k,
    stride_w2t_k, stride_w2t_o,
    stride_om, stride_on,
    BM: tl.constexpr, BN1: tl.constexpr, BK1: tl.constexpr,
    BN2: tl.constexpr, BK2: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_o = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    m_mask = offs_m < M

    # ---- fc1: out[m, h] = sum_k x[m, k] * w1[h, k] ----
    offs_h = tl.arange(0, BN1)
    offs_k1 = tl.arange(0, BK1)
    acc1 = tl.zeros((BM, BN1), dtype=tl.float32)
    for k0 in range(0, H, BK1):
        k_off = k0 + offs_k1
        a = tl.load(x_ptr + offs_m[:, None] * stride_xm + k_off[None, :] * stride_xk,
                    mask=m_mask[:, None], other=0.0).to(tl.float32)
        b = tl.load(w1_ptr + offs_h[None, :] * stride_w1n + k_off[:, None] * stride_w1k).to(tl.float32)
        acc1 += tl.sum(a[:, :, None] * b[None, :, :], axis=1)
    bias1 = tl.load(b1_ptr + offs_h).to(tl.float32)
    acc1 += bias1[None, :]

    # SELU + Threshold(0.0, 0.0)
    scale = 1.0507009873554804934193349852946
    alpha = 1.6732632423543772840177697317666
    y = tl.where(acc1 > 0, scale * acc1, scale * alpha * (tl.exp(acc1) - 1.0))
    y = tl.where(y > 0.0, y, 0.0)
    h2 = y.to(h_ptr.dtype.element_ty)

    # store the intermediate activation to global memory
    tl.store(h_ptr + offs_m[:, None] * H + offs_h[None, :], h2, mask=m_mask[:, None])

    # ---- fc2: out[m, o] = sum_h h[m, h] * w2t[h, o] ----
    offs_o = pid_o * BN2 + tl.arange(0, BN2)
    offs_k2 = tl.arange(0, BK2)
    acc2 = tl.zeros((BM, BN2), dtype=tl.float32)
    for k0 in range(0, H, BK2):
        a3 = tl.load(h_ptr + offs_m[:, None] * H + (k0 + offs_k2)[None, :],
                     mask=m_mask[:, None], other=0.0).to(tl.float32)
        b = tl.load(w2t_ptr + (k0 + offs_k2)[None, :] * stride_w2t_k + offs_o[None, :] * stride_w2t_o).to(tl.float32)
        acc2 += tl.sum(a3[:, :, None] * b[None, :, :], axis=1)

    bias2 = tl.load(b2_ptr + offs_o).to(tl.float32)
    acc2 += bias2[None, :]

    out = acc2.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs_m[:, None] * stride_om + offs_o[None, :] * stride_on,
             out, mask=m_mask[:, None])


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.fc1 = torch.nn.Linear(input_size, hidden_size)
        self.fc2 = torch.nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        H = self.hidden_size
        O = self.output_size

        # transpose w2 to [H, O] so fc2 is a standard [M,H] @ [H,O] reduction
        w2t = self.fc2.weight.t().contiguous()
        h = torch.empty((M, H), dtype=x.dtype, device=x.device)
        out = torch.empty((M, O), dtype=x.dtype, device=x.device)
        BM, BN1, BK1 = 16, 16, 16
        BN2, BK2 = 16, 16
        grid = (triton.cdiv(M, BM), triton.cdiv(O, BN2))
        _fused_kernel[grid](
            x, self.fc1.weight, self.fc1.bias, w2t, self.fc2.bias, h, out,
            M, H, O,
            x.stride(0), x.stride(1),
            self.fc1.weight.stride(0), self.fc1.weight.stride(1),
            w2t.stride(0), w2t.stride(1),
            out.stride(0), out.stride(1),
            BM=BM, BN1=BN1, BK1=BK1,
            BN2=BN2, BK2=BK2,
        )
        return out
