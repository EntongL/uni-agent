import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C_in, C_out, W, W_out,
    stride, padding, dilation,
    K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_OC: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_oc = tl.program_id(1)
    pid_t = tl.program_id(2)

    oc_idx = pid_oc * BLOCK_OC + tl.arange(0, BLOCK_OC)
    t_idx = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    oc_ok = oc_idx < C_out
    t_ok = t_idx < W_out

    acc = tl.zeros((BLOCK_OC, BLOCK_T), dtype=x_ptr.dtype.element_ty)

    for ic in range(C_in):
        for k in tl.static_range(K):
            pos = t_idx * stride - padding + k * dilation
            valid = t_ok & (pos >= 0) & (pos < W)
            xv = tl.load(x_ptr + pid_b * C_in * W + ic * W + pos,
                         mask=valid, other=0.0)
            wv = tl.load(w_ptr + oc_idx * C_in * K + ic * K + k,
                         mask=oc_ok, other=0.0)
            acc += wv[:, None] * xv[None, :]

    if HAS_BIAS:
        bias = tl.load(b_ptr + oc_idx, mask=oc_ok, other=0.0)
        acc += bias[:, None]

    out_ptrs = out_ptr + pid_b * C_out * W_out + oc_idx[:, None] * W_out + t_idx[None, :]
    tl.store(out_ptrs, acc, mask=(oc_ok[:, None] & t_ok[None, :]))


def _run_probe(x):
    """Replicate evaluator: load reference Model, copy its state_dict into
    ModelNew, compare Triton output to the nn.Conv1d golden. Prints diagnostic."""
    import importlib
    ref = importlib.import_module("reference")
    try:
        dev = x.device
        refm = ref.Model(*ref.get_init_inputs()).to(dev)
        candm = ModelNew(*ref.get_init_inputs()).to(dev)
        candm.load_state_dict(refm.state_dict(), strict=True)
        xx = x.to(dev)
        golden = refm(xx)
        trit = candm(xx)
        torch.cuda.synchronize()
        refm2 = ref.Model(*ref.get_init_inputs()).to(dev)
        refm2.load_state_dict(refm.state_dict(), strict=True)
        ref2 = refm2(xx)
        torch.cuda.synchronize()
        d = torch.abs(golden - trit).double()
        dg = torch.abs(golden - ref2).double()
        rel = d / (torch.abs(golden.double()) + 1e-12)
        print("PROBE dtypes", x.dtype, x.device, "shape", tuple(x.shape),
              "conv_weight", tuple(candm.weight.shape), "has_bias", candm.bias)
        print("PROBE golden maxabs", golden.double().abs().max().item(),
              "out numel", golden.numel())
        print("PROBE trit-vs-golden maxabs %.6e maxrel %.6e meanabs %.6e" % (
              d.max().item(), rel.max().item(), d.mean().item()))
        print("PROBE ref2-vs-golden maxabs %.6e meanabs %.6e" % (
              dg.max().item(), dg.mean().item()))
        print("PROBE weight dtype", candm.weight.dtype, "x dtype", xx.dtype)
        print("PROBE conv stride/pad/dil/bias", candm.stride, candm.padding,
              candm.dilation, candm.bias)
    except Exception as e:
        import traceback
        print("PROBE-EXC", repr(e))
        traceback.print_exc()


class ModelNew(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias

        k = kernel_size
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, k))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        if bias:
            fan_in = in_channels * k
            bound = 1.0 / (fan_in ** 0.5)
            self.bias_param = nn.Parameter(torch.empty(out_channels))
            nn.init.uniform_(self.bias_param, -bound, bound)
        else:
            self.register_buffer("bias_param", torch.zeros(out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C_in, W = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        stride = self.stride
        padding = self.padding
        dilation = self.dilation

        W_out = (W + 2 * padding - dilation * (K - 1) - 1) // stride + 1
        out = torch.empty((B, C_out, W_out), dtype=x.dtype, device=x.device)

        BLOCK_OC = 32
        BLOCK_T = 16
        grid = (B, triton.cdiv(C_out, BLOCK_OC), triton.cdiv(W_out, BLOCK_T))
        _conv1d_kernel[grid](
            x, self.weight, self.bias_param, out,
            B, C_in, C_out, W, W_out,
            stride, padding, dilation,
            K=K,
            HAS_BIAS=self.bias,
            BLOCK_OC=BLOCK_OC,
            BLOCK_T=BLOCK_T,
        )
        return out
