"""
Element-wise non-linear activation functions and their derivatives for Part 2
multi-layer neural networks and residual blocks.
"""

from typing import Callable, Tuple
import numpy as np


def tanh_activation(Z: np.ndarray) -> np.ndarray:
    
    """ Compute element-wise tanh(Z) (hyperbolic tangent) for a matrix of shape (n_out, m). """
    
    return np.tanh(Z)


def tanh_derivative(Z: np.ndarray) -> np.ndarray:
    
    """Compute element-wise derivative of tanh, which is: 1 - tanh(Z)^2."""
    
    neg_Z = np.negative(np.power(tanh_activation(Z),2.0))   #- np.tanh(Z) ** 2
    return np.add(neg_Z,1.0)


def relu_activation(Z: np.ndarray) -> np.ndarray:
    """Compute element-wise ReLU: max(0, Z)."""

    return np.maximum(0.0,Z)


def relu_derivative(Z: np.ndarray) -> np.ndarray:
    """Compute element-wise subgradient of ReLU: 1 where Z > 0, else 0."""

    return np.where(Z > 0, 1.0, 0.0)


def get_activation(name: str) -> Tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]:
    """
    Return a pair (activation_fn, derivative_fn) by name ('tanh' or 'relu')
    if name!='tanh' and name+='relu' --> raise error
    """
    key = name.strip().lower()
    if key == "tanh":
        return tanh_activation, tanh_derivative
    if key == "relu":
        return relu_activation, relu_derivative
    raise ValueError(f"Unsupported activation '{name}'. Expected 'tanh' or 'relu'.")
