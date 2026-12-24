"""
Element-wise non-linear activation functions and their derivatives for Part 2
multi-layer neural networks and residual blocks.
"""

from typing import Callable, Tuple
import numpy as np


def tanh_activation(Z: np.ndarray) -> np.ndarray:
    """
    Compute the hyperbolic tangent activation element-wise: Y = tanh(Z).

    Args:
        Z (np.ndarray, shape (n_out, m)): Pre-activation linear output matrix,
            where `n_out` is the layer width and `m` is the mini-batch size.

    Returns:
        np.ndarray, shape (n_out, m): Activated outputs in (-1, 1).
    """
    #Implements element-wise tanh(Z)
    return np.tanh(Z)


def tanh_derivative(Z: np.ndarray) -> np.ndarray:
    """
    Compute the element-wise derivative of tanh with respect to pre-activation Z:
        d(tanh(Z)) / dZ = 1 - tanh(Z)^2.

    Args:
        Z (np.ndarray, shape (n_out, m)): Pre-activation matrix cached during
            the forward pass.

    Returns:
        np.ndarray, shape (n_out, m): Element-wise local derivative dY / dZ.
    """
    #Implements 1.0 - np.tanh(Z) ** 2
    neg_Z = np.negative(np.power(tanh_activation(Z),2.0))#- np.tanh(Z) ** 2
    return np.add(neg_Z,1.0)


def relu_activation(Z: np.ndarray) -> np.ndarray:
    """
    Compute the Rectified Linear Unit (ReLU) activation element-wise:
        Y = max(0, Z).

    Args:
        Z (np.ndarray, shape (n_out, m)): Pre-activation linear output matrix.

    Returns:
        np.ndarray, shape (n_out, m): Activated outputs in [0, inf).
    """
    # Implements np.maximum(0.0, Z)
    return np.maximum(0.0,Z)


def relu_derivative(Z: np.ndarray) -> np.ndarray:
    """
    Compute the element-wise subgradient of ReLU with respect to Z:
        d(ReLU(Z)) / dZ = 1 if Z > 0 else 0.

    Args:
        Z (np.ndarray, shape (n_out, m)): Pre-activation matrix cached during
            the forward pass.

    Returns:
        np.ndarray, shape (n_out, m): Binary mask (float64) of shape (n_out, m).
    """
    # Implements (Z > 0).astype(Z.dtype)
    return np.where(Z > 0, 1.0, 0.0)


def get_activation(name: str) -> Tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]:
    """
    Retrieve an `(activation_fn, derivative_fn)` pair by string identifier.

    Args:
        name (str): Activation name, either `"tanh"` or `"relu"` (case-insensitive).

    Returns:
        Tuple[Callable, Callable]: `(act_fn, act_grad_fn)` operating on arrays
            of shape `(n_out, m)`.

    Raises:
        ValueError: If `name` is not `"tanh"` or `"relu"`.
    """
    key = name.strip().lower()
    if key == "tanh":
        return tanh_activation, tanh_derivative
    if key == "relu":
        return relu_activation, relu_derivative
    raise ValueError(f"Unsupported activation '{name}'. Expected 'tanh' or 'relu'.")
