from SoftMax import softmax_loss
from data_utils import load_data
from sgd import sgd
import numpy as np
import matplotlib.pyplot as plt




Yt, Ct, Yv, Cv = load_data("PeaksData.mat")
X = np.vstack([Yt, np.ones((1, Yt.shape[1]))])   # adding bias term
n = X.shape[0]
l = Ct.shape[0]
W = np.random.randn(n, l)