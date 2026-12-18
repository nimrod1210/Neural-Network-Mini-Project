"""
Numerical verification suite for Part 2:
  1. Per-layer Jacobian transpose identity check: <u, J v> == <v, J^T u>
     with respect to inputs X and trainable parameters (W, b) / (W1, b1, W2).
  2. Finite-difference directional derivative check:
     |F(theta + eps * d) - F(theta) - eps * <grad_F(theta), d>| = O(eps^2)
     for both MLP and ResNet `NeuralNetwork` instances.
"""

import numpy as np
from layers import DenseLayer, ResidualBlock
from neural_net import NeuralNetwork


def verify_dense_layer_jacobian(n_in: int = 4, n_out: int = 5, m: int = 6, activation: str = "tanh", seed: int = 0) -> None:
    """
    Verify `DenseLayer.backward` against finite-difference Jacobian-vector products
    for inputs `X`, weights `W`, and bias `b`.

    Args:
        n_in (int, optional): Input dimension. Defaults to 4.
        n_out (int, optional): Output dimension. Defaults to 5.
        m (int, optional): Batch size. Defaults to 6.
        activation (str, optional): Activation function (`"tanh"` or `"relu"`).
            Defaults to `"tanh"`.
        seed (int, optional): Random seed. Defaults to 0.

    Returns:
        None: Prints directional derivative residuals across shrinking `eps` values.
    """
    # TODO: Instantiate DenseLayer, sample random X, perturbation dX/dW/db, and
    #       upstream test vector U; verify <U, J_X dX> == <G_X, dX> and parameter grads.
    raise NotImplementedError


def verify_residual_block_jacobian(n_hid: int = 5, m: int = 6, activation: str = "tanh", seed: int = 1) -> None:
    """
    Verify `ResidualBlock.backward` against finite-difference Jacobian-vector
    products for inputs `X` and parameters `(W1, b1, W2)`.

    Args:
        n_hid (int, optional): Hidden feature dimension. Defaults to 5.
        m (int, optional): Batch size. Defaults to 6.
        activation (str, optional): Activation function (`"tanh"` or `"relu"`).
            Defaults to `"tanh"`.
        seed (int, optional): Random seed. Defaults to 1.

    Returns:
        None: Prints directional derivative residuals across shrinking `eps` values.
    """
    # TODO: Instantiate ResidualBlock, sample random X, perturbations, and U;
    #       verify <U, J v> == <J^T U, v> to ~1e-10 relative error.
    raise NotImplementedError


def verify_network_gradient(arch: str = "resnet", activation: str = "tanh", seed: int = 2) -> None:
    """
    Verify `NeuralNetwork.loss_and_grad` using the O(eps^2) Taylor remainder test
    across eps in {1e-1, 1e-2, ..., 1e-7}.

    Args:
        arch (str, optional): Network architecture (`"mlp"` or `"resnet"`).
            Defaults to `"resnet"`.
        activation (str, optional): Hidden activation (`"tanh"` or `"relu"`).
            Defaults to `"tanh"`.
        seed (int, optional): Random seed. Defaults to 2.

    Returns:
        None: Prints first-order vs. second-order error table confirming slope ~ 2.
    """
    # TODO: Build a small NeuralNetwork on synthetic (X, C), sample unit direction d,
    #       and print |F(theta + eps*d) - F(theta)| vs |F(theta + eps*d) - F(theta) - eps*g^T d|.
    raise NotImplementedError


if __name__ == "__main__":
    print("=== Verifying DenseLayer Jacobian ===")
    verify_dense_layer_jacobian(activation="tanh")

    print("\n=== Verifying ResidualBlock Jacobian ===")
    verify_residual_block_jacobian(activation="tanh")

    print("\n=== Verifying Full MLP Gradient ===")
    verify_network_gradient(arch="mlp", activation="tanh")

    print("\n=== Verifying Full ResNet Gradient ===")
    verify_network_gradient(arch="resnet", activation="tanh")
