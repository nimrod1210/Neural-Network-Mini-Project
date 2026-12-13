import os
import numpy as np
import matplotlib.pyplot as plt
from SoftMax import softmax_loss, add_bias
from data_utils import load_data
"""
Gradient test for the softmax

Verifies that softmax_loss returns the correct gradient with respect to W,
using taylor's for a random direction D

    zero order:  |F(W + eps*D) - F(W)|= O(eps)
    first order: |F(W + eps*D) - F(W) - eps * <grad F(W), D>| = O(eps^2)

eps/2 should divide the:
zero-order error  - by ~2 
first-order error by ~4.
If the gradient is wrong, the first-order error ~2  (=O(eps)).
"""

def gradient_test(F, X, C, W, num_iters=10, eps0=1.0):
    """
    Run the gradient test for an function F at the point W.
    Parameters:
    F : F(X, C, W) -> (loss, grad), where grad has the same shape as W.
    X : Input data, one sample per column, with the bias row already added.
    C : One-hot labels, one sample per column.
    W : Point at which the gradient is tested.
    num_iters :  Number of eps values to test; eps is halved at each iteration.
    eps0 : float

    Returns:
    zero_order : list of float - |F(W + eps*D) - F(W)| for each eps, expected to decay as O(eps).
    first_order : list of float - |F(W + eps*D) - F(W) - eps * <grad F(W), D>| for each eps,  expected to decay as O(eps^2).
    """
    
    f0, g0 = F(X, C, W)
    D = np.random.randn(*W.shape)
    #matrices of more dimensions then 2d
    D = D / np.linalg.norm(D)

    zero_order = []   
    first_order = []     
    eps = eps0
    for i in range(num_iters):
        f_eps, _ = F(X, C, W + eps * D)
        zero_order.append(abs(f_eps - f0))                              # (5)
        first_order.append(abs(f_eps - f0 - eps * np.sum(g0 * D)))      # (6)
        eps = eps / 2.0                           
    return zero_order, first_order


if __name__ == "__main__":
    np.random.seed(0)
    Yt, Ct, _, _ = load_data("PeaksData.mat")
    X = add_bias(Yt)
    n, l = X.shape[0], Ct.shape[0]
    W = np.random.randn(n, l)

    eps0 = 1.0
    num_iters = 10
    zero, first = gradient_test(softmax_loss, X, Ct, W, num_iters=num_iters, eps0=eps0)

    print("Zero-order ratios  (expected ~2.0):", [round(zero[i] / zero[i + 1], 3) for i in range(len(zero) - 1)])
    print("First-order ratios (expected ~4.0):", [round(first[i] / first[i + 1], 3) for i in range(len(first) - 1)])

    eps_values = [eps0 * (0.5 ** i) for i in range(num_iters)]

    plt.figure(figsize=(7, 5))
    plt.loglog(eps_values, zero, "o-",color="#1f3a93", label=r"$|F(W+\epsilon D) - F(W)|$ — expected $O(\epsilon)$")
    plt.loglog(eps_values, first, "s-",color="#c0392b", label=r"$|F(W+\epsilon D) - F(W) - \epsilon\langle\nabla F, D\rangle|$ — expected $O(\epsilon^2)$")
    plt.gca().invert_xaxis()
    plt.xlabel(r"$\epsilon$")
    plt.ylabel("Error")
    plt.title("Gradient Test — Softmax Loss wrt W")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "part1")
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.savefig(os.path.join(FIG_DIR, "grad_test_softmax.png"), dpi=150)
    plt.show()
