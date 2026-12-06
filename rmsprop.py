import numpy as np

def rmsprop(F,X,C,W0,lr=0.01,batch_size=64,num_epochs=100,rho=0.9,eps=1e-8,Xv=None,Cv=None,acc_fn=None,subsample_size=None,lr_decay=1.0,seed=None,):
    """
    Maintains an exponential moving average of squared gradients to prevent
    the learning rate from decaying prematurely:
        S <- rho * S + (1 - rho) * grad^2
        W <- W - (lr / (sqrt(S) + eps)) * grad

    Args:
        F (callable): Objective F(X_batch, C_batch, W) -> (loss, grad).
        X (np.ndarray, shape (n, m)): Training inputs (including bias row).
        C (np.ndarray, shape (l, m)): Training targets.
        W0 (np.ndarray, shape (n, l)): Initial weight matrix.
        lr (float): Initial global learning rate. Defaults to 0.01.
        batch_size (int): Number of samples per mini-batch update. Defaults to 64.
        num_epochs (int): Number of full passes over the training set. Defaults to 100.
        rho (float): Exponential decay rate for the moving average of squared gradients. Defaults to 0.9.
        eps (float): Small constant to prevent division by zero. Defaults to 1e-8.
        Xv (np.ndarray, optional): Validation inputs of shape (n, m_v). Defaults to None.
        Cv (np.ndarray, optional): Validation targets of shape (l, m_v). Defaults to None.
        acc_fn (callable, optional): Accuracy function acc_fn(X_eval, C_eval, W) -> float (%).
        subsample_size (int, optional): Random subset size for per-epoch metric evaluation.
        lr_decay (float): Multiplicative decay applied to `current_lr` after each epoch.
        seed (int, optional): Random seed for reproducible shuffling and subsampling.

    Returns:
        W (np.ndarray, shape (n, l)): Learned weight matrix after `num_epochs`.
        history (dict[str, list[float]]): Per-epoch 'train_loss', 'val_loss', 'train_acc', 'val_acc'.
    """
    rng = np.random.default_rng(seed)#create an isolated numpy random generator
    #so the random shuffling (the manner shuffleing is preformed not that the reasoning for us
    # to put it in the code is random) doesnt intefere with other random states
    #like for the subsample option
    W = W0.copy().astype(float)#clone the W0 so we could use it for claculations without
    #loosing the original
    S = np.zeros_like(W)  # Exponential moving average of squared gradients
    m = X.shape[1]#total number of training samples (number of columns)
    current_lr = lr#starting step size or learning rate
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    
    #runs one full pass over the training set per iteration.
    for _ in range(num_epochs):
        # Shuffle columns using the seeded random generator
        indices = rng.permutation(m)
        X_shuffled = X[:, indices]
        C_shuffled = C[:, indices]
        # Mini-batch RMSProp updates
        for i in range(0, m, batch_size):
            X_batch = X_shuffled[:, i : i + batch_size]
            C_batch = C_shuffled[:, i : i + batch_size]
            _, grad = F(X_batch, C_batch, W)
            S = rho * S + (1.0 - rho) * (grad ** 2)
            W -= (current_lr / (np.sqrt(S) + eps)) * grad

        # Track training metrics
        if subsample_size is not None and subsample_size < m:
            sub_idx = rng.choice(m, size=subsample_size, replace=False)
            X_eval, C_eval = X[:, sub_idx], C[:, sub_idx]
        else:
            X_eval, C_eval = X, C

        t_loss, _ = F(X_eval, C_eval, W)
        history["train_loss"].append(t_loss)
        if acc_fn is not None:
            history["train_acc"].append(acc_fn(X_eval, C_eval, W))

        # Track validation metrics if provided
        if Xv is not None and Cv is not None:
            mv = Xv.shape[1]
            if subsample_size is not None and subsample_size < mv:
                v_idx = rng.choice(mv, size=subsample_size, replace=False)
                Xv_eval, Cv_eval = Xv[:, v_idx], Cv[:, v_idx]
            else:
                Xv_eval, Cv_eval = Xv, Cv

            v_loss, _ = F(Xv_eval, Cv_eval, W)
            history["val_loss"].append(v_loss)
            if acc_fn is not None:
                history["val_acc"].append(acc_fn(Xv_eval, Cv_eval, W))

        current_lr *= lr_decay

    return W, history