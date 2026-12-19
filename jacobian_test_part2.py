"""
Numerical verification suite for Part 2:
  1. Per-layer Jacobian transpose identity check: <u, J v> == <v, J^T u>
     with respect to inputs X and trainable parameters (W, b) / (W1, b1, W2).
  2. Finite-difference directional derivative check:
     |F(theta + eps * d) - F(theta) - eps * <grad_F(theta), d>| = O(eps^2)
     for both MLP and ResNet `NeuralNetwork` instances.
  3. Log-log convergence plots saved to `figures/part2/jacobian_plots/` for all variables.
"""

import os
import numpy as np
from layers import DenseLayer, ResidualBlock
from neural_net import NeuralNetwork
import matplotlib.pyplot as plt
#_______________________________________________________________________________
#------------------------------------globals-----------------------------------
#_______________________________________________________________________________
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PLOT_DIR = os.path.join(SCRIPT_DIR, "figures", "part2", "jacobian_plots")
#_______________________________________________________________________________
#------------------------------------globals-----------------------------------
#_______________________________________________________________________________



#_______________________________________________________________________________
#------------------------------------helpers------------------------------------
#_______________________________________________________________________________
# Helper turns vector output Y into scalar g(v) = <U, Y>, or keeps scalar F(v)
# the mathematical core of the Direct Jacobian-Transposed Test
# --- Scalar projection g(v) ---
# Direct Jacobian-Transposed trick: instead of forming the full Jacobian matrix J_v,
# wrap the layer output Y = f(v) in the Frobenius inner product <U, Y>_F = sum(U * Y)
# = vec(U)^T vec(Y). This turns J_v into a scalar function whose gradient is J_v^T U
# (literally what `layer.backward(U)` returns).
# When U is None (full network loss F), the output is already scalar (equiv. U = 1).
def scalar_val(out,U: np.ndarray = None):
    return float(out) if U is None else float(np.sum(U * out))

def _run_directional_check(label:str, eval_fun, v0:np.ndarray, grad_v:np.ndarray, rng: np.random.Generator,U: np.ndarray = None, eps_fd: float = 1e-5):
    """
    Test analytic `grad_v` against finite differences along a 1D slice:
        phi(eps) = g(v0 + eps * d),
    where:
      - Layer tests (U given):     g(v) = <U, f(v)>_F  =>  grad_g(v0) = J_v^T U
      - Full-network (U is None):  g(v) = F(X, C, v)   =>  grad_g(v0) = grad_F(v0)

    By the chain rule and transpose (adjoint) identity, the true slope at 0 is:
        phi'(0) = <U, J_v d>_F = <J_v^T U, d>_F = <grad_g(v0), d>_F.

    Runs:
      (a) Central finite-difference check of <U, J_v d>_F == <grad_v, d>_F at eps_fd.
      (b) Forward Taylor remainder test across eps in {1e-1, ..., 1e-7}.
    """
    # --- Random unit direction d ---
    # Sample i.i.d. N(0, 1) entries and normalize by the Frobenius norm ||d||_F = 1.
    # - Gaussian + normalize is isotropic (uniform on the unit hypersphere): unlike
    #   a single axis e_i or all-ones, it probes every entry simultaneously and has
    #   probability 0 of landing orthogonal to a nonzero gradient bug E (i.e. <E, d> = 0).
    # - Unnormalized Gaussian arrays have typical norm ~sqrt(N), so dividing by ||d||_F
    #   forces ||eps * d||_F == eps exactly, keeping step scales comparable across layers.
    d = rng.standard_normal(v0.shape)
    d = d / np.linalg.norm(d)
    # Central finite-difference Jacobian-transpose identity check
    # --- (a) Central finite-difference identity check ---
    # Expanding phi(+eps) and phi(-eps) around eps = 0 and subtracting cancels phi(0)
    # and all even powers (including the quadratic term 0.5 * eps^2 * phi''(0)):
    #     (phi(+eps) - phi(-eps)) / (2 * eps) = phi'(0) + (eps^2 / 6) * phi'''(0) + O(eps^4).
    # Optimal eps_fd balances O(eps^2) truncation error against O(eps_mach / eps) float64
    # cancellation error -> eps* ~ eps_mach^(1/3) ~ 6e-6; eps_fd = 1e-5 sits right in
    # the desired spot, reaching ~O(eps_mach^(2/3)) ~ 1e-10 to 1e-11 accuracy.
    out_plus = eval_fun(v0 + eps_fd * d)
    out_minus = eval_fun(v0 - eps_fd * d)
    lhs = (scalar_val(out_plus,U=U) - scalar_val(out_minus,U=U)) / (2.0 * eps_fd)  # ~ <U, J_v d>_F
    rhs = float(np.sum(grad_v * d))                                         # <J_v^T U, d>_F
    # Scale-independent relative error; 1e-15 floor prevents division by zero
    rel_err = abs(lhs-rhs)/max(abs(lhs), abs(rhs), 1e-15)
    
    # --- (b) Forward Taylor remainder test over eps in {1e-1, ..., 1e-7} ---
    # From the one-sided Taylor expansion:
    #     g(v0 + eps * d) = g(v0) + eps * <grad_true, d> + 0.5 * eps^2 * d^T H d + O(eps^3)
    epsilons = np.array([10.0 ** (-k) for k in range(1, 8)])
    g0 = scalar_val(eval_fun(v0),U=U)
    err0 = np.zeros(len(epsilons))
    err1 = np.zeros(len(epsilons))

    for i, eps in enumerate(epsilons):
        g_eps = scalar_val(eval_fun(v0 + eps * d),U=U)

        # 0th-order error: |eps * <grad_true, d> + O(eps^2)| ~ C_1 * eps (slope ~ 1).
        err0[i] = abs(g_eps - g0)

        # 1st-order remainder: |eps * <grad_true - grad_code, d> + 0.5 * eps^2 * d^T H d + ...|
        # - Exact gradient (error = 0): linear term cancels -> C_2 * eps^2 (slope ~ 2).
        # - Buggy gradient (error != 0): linear term survives -> stays parallel to err0 (slope ~ 1).
        err1[i] = abs(g_eps - g0 - eps * rhs)

    # Edge case: when f(v) is strictly linear in v (e.g., ResidualBlock W2), the Hessian H
    # and all higher derivatives are identically 0, so a correct gradient leaves only
    # float64 round-off (~1e-15 to 1e-16) across all eps -> flat line, not slope 2.
    is_exact_linear = bool(np.max(err1) < 1e-12)

    # Taking log10 turns E(eps) ~ C * eps^p into log10(E) ~ p * log10(eps) + log10(C),
    # so a linear fit (polyfit deg 1) recovers the convergence order p directly.
    # Restrict fit to eps >= 1e-5 because at 1e-6/1e-7 the true eps^2 term (~1e-12..1e-14)
    # hits float64 cancellation noise (~1e-15..1e-16) and flattens into a "hockey stick".
    # Floor at 1e-30 guards log10 against exact zeros.
    fit_mask = epsilons >= 1e-5
    log_eps = np.log10(epsilons[fit_mask])
    slope0 = float(np.polyfit(log_eps, np.log10(np.maximum(err0[fit_mask], 1e-30)), 1)[0])
    slope1 = float(np.polyfit(log_eps, np.log10(np.maximum(err1[fit_mask], 1e-30)), 1)[0])

    passed = ((rel_err < 1e-8) and (0.9 <= slope0 <= 1.1)and (is_exact_linear or (1.85 <= slope1 <= 2.15)))

    # Print summary header + per-epsilon table
    status = "PASS" if passed else "FAIL"
    slope1_str = "exact linear (round-off)" if is_exact_linear else f"{slope1:.3f}"
    print(f"\n[{status}] {label}")
    print(f"  Central FD identity: <U, J d> = {lhs:+.8e} | <J^T U, d> = {rhs:+.8e} | rel_err = {rel_err:.2e}")
    print(f"  Fitted slopes [1e-1..1e-5]: slope0 = {slope0:.3f} (expect ~1), slope1 = {slope1_str}")
    print(f"  {'eps':>8s} | {'|g(v+ed)-g(v)|':>14s} | {'|...-e<g,d>|':>14s}")
    print(f"  {'-' * 42}")
    for eps, e0, e1 in zip(epsilons, err0, err1):
        print(f"  {eps:8.0e} | {e0:14.4e} | {e1:14.4e}")

    return {
        "label": label,
        "epsilons": epsilons,
        "err0": err0,
        "err1": err1,
        "slope0": slope0,
        "slope1": slope1,
        "rel_err": rel_err,
        "is_exact_linear": is_exact_linear,
    }
    
def _plot_result(ax, res: dict) -> None:
    """Plot O(eps) vs O(eps^2) convergence curves on a log-log subplot."""
    eps = res["epsilons"]
    # Floor at 1e-17 so exact zeros never get dropped by log scaling
    err0 = np.maximum(res["err0"], 1e-17)
    err1 = np.maximum(res["err1"], 1e-17)

    ax.loglog(eps, err0, "o-", label=rf"$|g(v+\epsilon d)-g(v)|$ (slope={res['slope0']:.2f})")

    if res["is_exact_linear"]:
        ax.loglog(eps, err1, "s-", label=r"$|...-\epsilon\langle d,g\rangle|$ (linear: round-off)")
    else:
        ax.loglog(eps, err1, "s-", label=rf"$|...-\epsilon\langle d,g\rangle|$ (slope={res['slope1']:.2f})")

    # Reference guide lines anchored at the largest step eps = 1e-1
    ref1 = err0[0] * (eps / eps[0])
    ax.loglog(eps, ref1, "--", color="gray", alpha=0.65, label=r"$O(\epsilon)$ ref")
    if not res["is_exact_linear"]:
        ref2 = err1[0] * (eps / eps[0]) ** 2
        ax.loglog(eps, ref2, ":", color="black", alpha=0.65, label=r"$O(\epsilon^2)$ ref")

    ax.invert_xaxis()  # Smaller epsilon moves left -> right
    ax.set_xlabel(r"$\epsilon$ (step size)")
    ax.set_ylabel("Absolute Error")
    ax.set_title(f"{res['label']}\n(rel_err={res['rel_err']:.1e})", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7.5)


def _make_layer_eval_fn(layer, X0: np.ndarray, attr: str, v0: np.ndarray):
    """Return a function evaluating layer.forward with `attr` temporarily set to `v`."""
    def eval_fn(v: np.ndarray) -> np.ndarray:
        if attr == "X":
            return layer.forward(v)
        setattr(layer, attr, v)
        try:
            return layer.forward(X0)
        finally:
            # Always restore the original parameter even if an error is raised
            setattr(layer, attr, v0)
    return eval_fn
    
    
#_______________________________________________________________________________
#----------------------------------helpers end----------------------------------
#_______________________________________________________________________________    
    

def verify_dense_layer_jacobian(
    n_in: int = 4,
    n_out: int = 5,
    m: int = 6,
    activation: str = "tanh",
    seed: int = 0,
    plot_dir: str = DEFAULT_PLOT_DIR,
) -> None:
    """
    Verify `DenseLayer.backward` against finite-difference Jacobian-vector
    products for inputs `X`, weights `W`, and bias `b`, and save log-log plots
    to `figures/part2/jacobian_dense_layer.png`.
    """
    
   
    # Step 7: Create a 1x3 Matplotlib figure (`fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))`).
    #
    # Step 8: Loop over `(ax, case)` together using `zip(axes, cases)`:
    #   a. Build `eval_fn = _make_layer_eval_fn(layer, X0, attr_name, base_value)`
    #      so varying one variable holds the other two fixed and restores them after.
    #   b. Run `res = _run_directional_check(label, eval_fn, base_value, analytic_grad, rng, U=U)`.
    #      (Must pass `U=U` here because layer.forward returns a matrix, not a scalar.)
    #   c. Plot into the subplot: `_plot_result(ax, res)`.
    #
    # Step 9: Finish and save the figure:
    #   - Add an overall title with `fig.suptitle(...)` (include `activation`).
    #   - Call `fig.tight_layout()` so labels/legends don't overlap.
    #   - Build `save_path = os.path.join(plot_dir, "jacobian_dense_layer.png")`.
    #   - Call `fig.savefig(save_path, dpi=150, bbox_inches="tight")` and print `save_path`.
    os.makedirs(plot_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    dense_layer = DenseLayer(n_in, n_out, activation=activation, rng=rng)
     #   - X0: random standard-normal input matrix, shape (n_in, m)
    #   - U : random standard-normal upstream/dual vector, shape (n_out, m)
    X0 = rng.standard_normal((n_in,m))
    U = rng.standard_normal((n_out, m))
    W0 = dense_layer.W.copy()
    b0 = dense_layer.b.copy()
    dense_layer.forward(X0)#to populate `_cache
    #  G_X  : (n_in, m)
    #  grads["W"]: (n_in, n_out)
    #  grads["b"]: (n_out, 1)
    G_X,grads = dense_layer.backward(U)
    test_cases = [ ("DenseLayer: X", "X", X0, G_X), ("DenseLayer: W", "W", W0, grads["W"]), ("DenseLayer: b", "b", b0, grads["b"])]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (label, attr, v0, gv) in zip(axes, test_cases):
        eval_fn = _make_layer_eval_fn(dense_layer, X0, attr, v0)
        res = _run_directional_check(label, eval_fn, v0, gv, rng, U=U)
        _plot_result(ax, res)

    fig.suptitle(f"Direct Jacobian-Transposed Test: DenseLayer ({activation})", fontsize=13)
    fig.tight_layout()
    save_path = os.path.join(plot_dir, "jacobian_dense_layer.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved plot -> {save_path}")


def verify_residual_block_jacobian(
    n_hid: int = 5,
    m: int = 6,
    activation: str = "tanh",
    seed: int = 1,
    plot_dir: str = DEFAULT_PLOT_DIR,
) -> None:
    """
    Verify `ResidualBlock.backward` against finite-difference Jacobian-vector
    products for inputs `X` and parameters `(W1, b1, W2)`, and save log-log
    plots to `figures/part2/jacobian_residual_block.png`.
    """
    os.makedirs(plot_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    residual_block = ResidualBlock(n_hid, activation=activation, rng=rng)
    # X0: standard normal, shape (n_hid, m)
    # U : standard normal, shape (n_hid, m)  (skip connection keeps Y shape == X shape)
    X0 = rng.standard_normal((n_hid,m))
    U = rng.standard_normal((n_hid, m))
    W1_0 = residual_block.W1.copy()
    b1_0 = residual_block.b1.copy()
    W2_0 = residual_block.W2.copy()
    #       G_X        : (n_hid, m)
    #       grads["W1"]: (n_hid, n_hid)
    #       grads["b1"]: (n_hid, 1)
    #       grads["W2"]: (n_hid, n_hid)
    #
    residual_block.forward(X0)#to populate `_cache
    G_X, grads = residual_block.backward(U)
    #   ( because Y = X + W2^T @ H is strictly linear in W2, its 2nd derivative
    #    w.r.t. W2 is 0; `_run_directional_check` detects `max(err1) < 1e-12` and marks
    #    it as exact-linear round-off automatically instead of failing slope1 != 2.)
    #
    test_cases = [
        ("ResidualBlock: X", "X", X0, G_X),
        ("ResidualBlock: W1", "W1", W1_0, grads["W1"]),
        ("ResidualBlock: b1", "b1", b1_0, grads["b1"]),
        ("ResidualBlock: W2", "W2", W2_0, grads["W2"]),
    ]
    
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    for ax, (label, attr, v0, gv) in zip(axes.ravel(), test_cases):
        eval_fn = _make_layer_eval_fn(residual_block, X0, attr, v0)
        res = _run_directional_check(label, eval_fn, v0, gv, rng, U=U)
        _plot_result(ax, res)

    fig.suptitle(f"Direct Jacobian-Transposed Test: ResidualBlock ({activation})", fontsize=13)
    fig.tight_layout()
    save_path = os.path.join(plot_dir, "jacobian_residual_block.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved plot -> {save_path}")


def verify_network_gradient(
    arch: str = "resnet",
    activation: str = "tanh",
    seed: int = 2,
    plot_dir: str = DEFAULT_PLOT_DIR,
) -> None:
    """
    Verify `NeuralNetwork.loss_and_grad` using the O(eps^2) Taylor remainder test
    across eps in {1e-1, 1e-2, ..., 1e-7}, and save a log-log plot to
    `figures/part2/jacobian_{arch}_gradient.png`.
    """
    
    os.makedirs(plot_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    d_in, hidden_dim, n_classes, m = 4, 8, 3, 12
    X = rng.standard_normal((d_in, m))
    labels = rng.integers(0, n_classes, size=m)
    C = np.zeros((n_classes, m))
    C[labels, np.arange(m)] = 1.0
    # Step 4: Instantiate `NeuralNetwork(...)` using `arch` ("mlp" or "resnet"),
    #   `activation` ("tanh"), and `rng` (match the exact keyword names of your
    #   `NeuralNetwork.__init__` signature; e.g., 3 hidden layers is enough to test
    #   both layer 0 DenseLayer and inner DenseLayer/ResidualBlock chaining).
    #
    N_net = NeuralNetwork(
        d_in= d_in,
        hidden_dim=hidden_dim,
        n_classes=n_classes,
        num_hidden_layers=3,
        arch=arch,
        activation=activation,
        seed=seed
    )

    theta0 = N_net.pack_params()#shape (P, 1)
    # Uses the updated (X, C, theta) order matching SoftMax.py, sgd.py, and rmsprop.py
    _, grad_theta0 = N_net.loss_and_grad(X, C, theta0)

    def eval_loss(th: np.ndarray) -> float:
        loss, _ = N_net.loss_and_grad(X, C, th)
        return loss

    # U=None because the network loss F(X, C, theta) is already a scalar
    label = f"Full {arch.upper()} Loss: theta ({activation})"
    res = _run_directional_check(label, eval_loss, theta0, grad_theta0, rng, U=None)

    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    _plot_result(ax, res)
    fig.suptitle(f"Full Network Gradient Test: {arch.upper()} ({activation})", fontsize=13)
    fig.tight_layout()
    save_path = os.path.join(plot_dir, f"jacobian_{arch}_gradient.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved plot -> {save_path}")

if __name__ == "__main__":
    print("=== Verifying DenseLayer Jacobian ===")
    verify_dense_layer_jacobian(activation="tanh")

    print("\n=== Verifying ResidualBlock Jacobian ===")
    verify_residual_block_jacobian(activation="tanh")

    print("\n=== Verifying Full MLP Gradient ===")
    verify_network_gradient(arch="mlp", activation="tanh")

    print("\n=== Verifying Full ResNet Gradient ===")
    verify_network_gradient(arch="resnet", activation="tanh")
