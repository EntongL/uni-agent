import torch
import torch.nn as nn
import triton
import triton.language as tl


# PyTorch nn.SELU defaults:
#   alpha = 1.6732632423543772848170429916717
#   scale = 1.0507009873554804934193349852946
_SELU_ALPHA = 1.6732632423543772848170429916717
_SELU_SCALE = 1.0507009873554804934193349852946


@triton.jit
def _softplus_selu_kernel(
    x_ptr,
    out_ptr,
    numel,
    selu_alpha,
    selu_scale,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)

    # Softplus (default beta=1, threshold=20): log(1 + exp(x))
    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))

    # SELU applied to the (always-positive) softplus output.
    y = tl.where(sp > 0, sp, selu_alpha * (tl.exp(sp) - 1.0))
    y = selu_scale * y

    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _softplus_selu_kernel[grid](
            x, out, numel, _SELU_ALPHA, _SELU_SCALE, BLOCK_SIZE=BLOCK_SIZE
        )
        return out.view(-1, self.input_features)


if __name__ == "__main__":
    from torch.nn import Softplus, SELU

    torch.manual_seed(0)
    batch_size = 64
    input_features = 128
    x = torch.randn(batch_size, input_features)

    ref_model = nn.Sequential(Softplus(), SELU())
    ref = ref_model(x.view(-1, input_features))
    out = ModelNew(input_features)(x)
    print("max abs err:", (ref - out).abs().max().item())
