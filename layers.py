"""
Differentiable hidden-layer modules for Part 2:
  - DenseLayer: Standard affine + non-linearity layer Y = sigma(W^T X + b)
  - ResidualBlock: Skip-connection layer Y = X + W2^T sigma(W1^T X + b1)

All layers follow the Part 1 column-major convention where input batch `X` has
shape `(n_in, m)` and weights `W` have shape `(n_in, n_out)`.
"""

from typing import Dict, Tuple
import numpy as np
from activations import get_activation


class DenseLayer:
    """
    Standard fully-connected neural network layer:
        Z = W^T X + b
        Y = sigma(Z)
    """

    def __init__(self, n_in: int, n_out: int, activation: str = "tanh", rng: np.random.Generator = None):
        """
        Initialize weights and bias for a dense layer.

        Args:
            n_in (int): Number of input features entering the layer.
            n_out (int): Number of output neurons produced by the layer.
            activation (str, optional): Non-linearity name (`"tanh"` or `"relu"`).
                Defaults to `"tanh"`.
            rng (np.random.Generator, optional): Random number generator for
                reproducible Xavier/He weight initialization.
        """
        self.n_in = n_in
        self.n_out = n_out
        self.activation_name = activation
        self.act_fn, self.act_grad_fn = get_activation(activation)

        if rng is None:
            rng = np.random.default_rng(42)

        # Choose weight standard deviation to keep signal variance stable across layers:
        #   - He normal for ReLU: std = sqrt(2 / n_in) (offsets ReLU zeroing half the inputs)
        #   - Xavier/Glorot normal for tanh: std = sqrt(2 / (n_in + n_out))
        activation_key = self.activation_name.strip().lower()
        scale =  np.sqrt(2.0 / n_in) if activation_key == "relu" else np.sqrt(2.0 / (n_in + n_out))
        # Random weights break neuron symmetry so each hidden unit learns a different feature
        self.W: np.ndarray = rng.normal(loc=0.0, scale=scale, size=(n_in, n_out))
        self.b: np.ndarray = np.zeros((n_out, 1))
        # Stores {"X": X, "Z": Z} during forward() for reuse in backward()
        self._cache: Dict[str, np.ndarray] = {}

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Compute the forward pass Y = sigma(W^T X + b) and cache intermediates
        needed for backpropagation.

        Args:
            X (np.ndarray, shape (n_in, m)): Input activations from the previous layer.

        Returns:
            Y (np.ndarray, shape (n_out, m)): Activated layer outputs.
        """
        Z = self.W.T @ X + self.b
        Y = self.act_fn(Z)
        self._cache["X"] = X
        self._cache["Z"] = Z
        return Y

    def backward(self, G_Y: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Compute gradients of the scalar loss F with respect to layer inputs X
        and parameters (W, b) given upstream gradient G_Y = dF / dY.

        Equations:
            G_Z = G_Y * sigma'(Z)           shape: (n_out, m)
            dW  = X @ G_Z.T                 shape: (n_in, n_out)
            db  = sum(G_Z, axis=1, keepdims=True)  shape: (n_out, 1)
            G_X = W @ G_Z                   shape: (n_in, m)

        Args:
            G_Y (np.ndarray, shape (n_out, m)): Upstream gradient dF / dY.

        Returns:
            G_X (np.ndarray, shape (n_in, m)): Gradient dF / dX passed to earlier layer.
            grads (dict[str, np.ndarray]): Dictionary with keys `"W"` (shape `(n_in, n_out)`)
                and `"b"` (shape `(n_out, 1)`).
        """
        X = self._cache["X"]
        Z = self._cache["Z"]
        #in this equation the alpha function is our activation fun
        G_Z = G_Y * self.act_grad_fn(Z)# dims: (n_out, m)
        dW  = X @ G_Z.T # (n_in, n_out)
        db  = np.sum(G_Z, axis=1, keepdims=True)    # (n_out, 1)
        G_X = self.W @ G_Z  # (n_in, m)
        grads = {"W": dW, "b": db}
        return G_X,grads

    def param_size(self) -> int:
        """
        Return the total number of trainable scalar parameters in this layer.

        Returns:
            int: n_in * n_out + n_out.
        """
        return self.W.size + self.b.size


class ResidualBlock:
    """
    Two-weight residual (ResNet) block preserving feature dimensionality:
        Z1 = W1^T X + b1
        H  = sigma(Z1)
        Y  = X + W2^T H
    """

    def __init__(self, n_hid: int, activation: str = "tanh", rng: np.random.Generator = None):
        """
        Initialize a square residual block mapping R^{n_hid} -> R^{n_hid}.

        Args:
            n_hid (int): Hidden feature dimension (must match input and output width).
            activation (str, optional): Non-linearity name (`"tanh"` or `"relu"`).
                Defaults to `"tanh"`.
            rng (np.random.Generator, optional): Random number generator for
                reproducible weight initialization.
        """
        self.n_in = n_hid
        self.n_out = n_hid
        self.activation_name = activation
        self.act_fn, self.act_grad_fn = get_activation(activation)

        if rng is None:
            rng = np.random.default_rng(42)

        # Initializes W1 of shape (n_hid, n_hid), b1 of shape (n_hid, 1),
        # and W2 of shape (n_hid, n_hid) (e.g., small scale so block starts near identity).
        
        # Choose weight standard deviation to keep signal variance stable across layers:
        #   - He normal for ReLU: std = sqrt(2 / n_hid) (offsets ReLU zeroing half the inputs)
        #   - Xavier/Glorot normal for tanh: std = sqrt(2 / (n_hid + n_hid))
        activation_key = self.activation_name.strip().lower()
        scale =  np.sqrt(2.0 / n_hid) if activation_key == "relu" else np.sqrt(2.0 / (n_hid + n_hid))
        # W1 uses full scale so the hidden branch has healthy signal variance
        self.W1: np.ndarray = rng.normal(loc=0.0, scale=scale, size=(n_hid, n_hid))
        self.b1: np.ndarray = np.zeros((n_hid, 1))
        # W2 uses a smaller scale (variance shrinks by 0.1^2 = 0.01) so the block starts near Y ≈ X
        self.W2: np.ndarray = rng.normal(loc=0.0, scale=0.1 * scale, size=(n_hid, n_hid))
        # Stores {"X": X, "Z1": Z1, "H": H} during forward() for reuse in backward()
        self._cache: Dict[str, np.ndarray] = {}

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Compute the residual forward pass Y = X + W2^T sigma(W1^T X + b1).

        Args:
            X (np.ndarray, shape (n_hid, m)): Input hidden states.

        Returns:
            Y (np.ndarray, shape (n_hid, m)): Output hidden states with skip connection.
        """
        Z1 = self.W1.T @ X +self.b1 # (n_hid, m) — b1 broadcasts from (n_hid, 1)
        #now Z1 = W1^T X + b1
        H = self.act_fn(Z1) # (n_hid, m)
        #now H = act_fn(Z1) = sigma(Z1) = sigma(W1^T X + b1)
        Y = X + self.W2.T @ H   # (n_hid, m)
        #Y = X + W2.T @ H = X + W2.T @ act_fn(Z1) = X + W2.T @ sigma(Z1) = X + W2.T @ sigma(W1^T X + b1)
        self._cache = {"X": X, "Z1": Z1, "H": H}
        return Y

    def backward(self, G_Y: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Compute gradients of scalar loss F with respect to X and (W1, b1, W2)
        given upstream gradient G_Y = dF / dY.

        Equations:
            dW2  = H @ G_Y.T                 shape: (n_hid, n_hid)
            G_H  = W2 @ G_Y                  shape: (n_hid, m)
            G_Z1 = G_H * sigma'(Z1)          shape: (n_hid, m)
            dW1  = X @ G_Z1.T                shape: (n_hid, n_hid)
            db1  = sum(G_Z1, axis=1, keepdims=True)  shape: (n_hid, 1)
            G_X  = G_Y + W1 @ G_Z1           shape: (n_hid, m)

        Args:
            G_Y (np.ndarray, shape (n_hid, m)): Upstream gradient dF / dY.

        Returns:
            G_X (np.ndarray, shape (n_hid, m)): Gradient dF / dX combining skip
                path G_Y and residual path W1 @ G_Z1.
            grads (dict[str, np.ndarray]): Dictionary with keys `"W1"`, `"b1"`, `"W2"`.
        """
        
        dW2  = self._cache["H"] @ G_Y.T # shape: (n_hid, n_hid)
        G_H  = self.W2 @ G_Y    #shape: (n_hid, m)
        G_Z1 = G_H * self.act_grad_fn(self._cache["Z1"])  #shape: (n_hid, m)
        dW1  = self._cache["X"] @ G_Z1.T       #shape: (n_hid, n_hid)
        db1  = np.sum(G_Z1, axis=1, keepdims=True)  #shape: (n_hid, 1)
        G_X  = G_Y + self.W1 @ G_Z1  #shape: (n_hid, m)
        grads = {
            "W1": dW1,
            "b1": db1,
            "W2": dW2,
        }
        return G_X,grads

    def param_size(self) -> int:
        """
        Return the total number of trainable scalar parameters in this block.

        Returns:
            int: 2 * (n_hid * n_hid) + n_hid.
        """
        return self.W1.size + self.b1.size + self.W2.size
