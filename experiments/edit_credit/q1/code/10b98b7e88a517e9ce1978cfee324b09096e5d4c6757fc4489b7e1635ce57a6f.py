import torch
import torch.nn as nn
import triton
import triton.language as tl

_CUDALLM_ABS_EXP_F64_SCALAR = 2.718281828459045
_CUDALLM_ABS_EXP_F64_SCALAR2 = 2.718281828459045


class ModelNew(nn.Module):

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (_forward(x), x, x, x)


def _forward(x: torch.Tensor) -> torch.Tensor:
    return (_cudallm_abs_exp_f64_scalar(x) * _CUDALLM_ABS_EXP_F64_SCALAR + _cudallm_f64_scalar(x, _CUDALLM_ABS_EXP_F64_SCALAR2) - _cudallm_abs_exp_f64_scalar(x))


def _cudallm_f64_scalar(x, s):
    return x * s


def _cudallm_abs_exp_f64_scalar(x):
    return torch.exp(torch.abs(x))
