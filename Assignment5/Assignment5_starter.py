"""Optional starter code for CSE 242 Assignment 5.

This is deliberately minimal. You may redesign the code structure completely.
"""

import math

import numpy as np
import torch


class GaussianMixtureEM:
    def __init__(self, n_components, max_iter=100, tol=1e-5, random_state=None, device=None):
        """
        n_components: number of clusters
        max_iter: the maximum number of iterations
        tol: tolerance, another aspect of the stopping condition
        random_state: How we initialize our random seed
        device: where the arrays live, "cuda" or "cpu" (default: the GPU if there is one)
        """
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _to_tensor(self, X):
        # float64: the expanded squared distance subtracts large numbers that nearly cancel
        return torch.as_tensor(X, dtype=torch.float64, device=self.device)

    def _initialize(self, X):
        rng = np.random.default_rng(self.random_state)
        # same starting spread for every cluster: the variance of each feature over all the data
        self.cov = torch.var(X, dim=0, unbiased=False).repeat(self.n_components, 1)
        # "some random location": k distinct data points
        chosen = rng.choice(X.shape[0], self.n_components, replace=False)
        self.means = X[torch.as_tensor(chosen, device=X.device)].clone()
        # each cluster equally likely a priori
        self.weights = torch.full((self.n_components,), 1.0 / self.n_components, dtype=X.dtype, device=X.device)

    def _weighted_log_prob(self, X):
        """log(pi_k) + log N(x_i; mu_k, diag(var_k)) for every example/component, shape (m, k)."""
        dim = X.shape[1]
        inv_var = 1.0 / self.cov  # (k, d)
        # sum_d (x - mu)^2 / var, expanded out. This means we don't 
        # have to use einops 
        mahalanobis_dist = (
            (X**2) @ inv_var.T
            - 2 * X @ (self.means * inv_var).T
            + torch.sum(self.means**2 * inv_var, dim=1)
        )
        # multiplying by dim, as we are summing over the feature space 
        log_norm = -0.5 * (dim * math.log(2 * math.pi) + torch.sum(torch.log(self.cov), dim=1))
        return torch.log(self.weights) + log_norm - 0.5 * mahalanobis_dist 

    def e_step(self, X):
        """Return posterior responsibilities for every example/component."""
        # r_ik = pi_k N(x_i; mu_k, var_k) / sum_j pi_j N(x_i; mu_j, var_j)
        # Done in log space: in 50 dimensions the densities underflow to 0.
        log_prob = self._weighted_log_prob(self._to_tensor(X))
        row_max = torch.max(log_prob, dim=1, keepdim=True).values
        log_evidence = row_max + torch.log(torch.sum(torch.exp(log_prob - row_max), dim=1, keepdim=True))
        # mean log-likelihood per example under the current parameters, used by fit to check convergence
        self.log_likelihood_ = float(torch.mean(log_evidence))
        return torch.exp(log_prob - log_evidence)

    def m_step(self, X, responsibilities, min_var=1e-6):
        # effective number of points in each component, shape (k,)
        n_k = torch.sum(responsibilities, dim=0) + 1e-10
        self.weights = n_k / X.shape[0]
        self.means = responsibilities.T @ X / n_k[:, None]
        # diagonal covariance: weighted E[x^2] - mean^2 per dimension, shape (k, d)
        self.cov = responsibilities.T @ (X**2) / n_k[:, None] - self.means**2 + min_var

    def fit(self, X):
        X = self._to_tensor(X)
        self._initialize(X)
        self.log_likelihood_history_ = []
        self.converged_ = False
        previous = -math.inf
        for iteration in range(1, self.max_iter + 1):
            responsibilities = self.e_step(X)
            self.log_likelihood_history_.append(self.log_likelihood_)
            # stop when the mean log-likelihood stops improving
            if self.log_likelihood_ - previous < self.tol:
                self.converged_ = True
                break
            previous = self.log_likelihood_
            self.m_step(X, responsibilities)
        self.n_iter_ = iteration
        return self

    def predict_proba(self, X):
        return self.e_step(X).cpu().numpy()


class Adam:
    def __init__(self, model, lr=1e-3, beta_1=0.9, beta_2=0.999, eps=1e-8):
        self.model=model
        self.alpha=lr
        self.beta_1=beta_1
        self.beta_2=beta_2
        self.eps=eps

        # one moving average per layer, same keys and shapes as model.layers
        self.moving_gradient_average = {}
        self.moving_gradient_average_squared = {}
        for k, v in model.layers.items():
            self.moving_gradient_average[k] = torch.zeros_like(v)
            self.moving_gradient_average_squared[k] = torch.zeros_like(v)
        self.t=0

    def step(self):
        """Update model.layers in place from model.gradients (call after model.backward)."""

        self.t+=1
        for k, v in self.model.layers.items():
            grad = self.model.gradients[k]

            prev_m = self.moving_gradient_average[k]
            next_m = self.beta_1 * prev_m + (1 - self.beta_1) * grad
            self.moving_gradient_average[k] = next_m

            prev_v = self.moving_gradient_average_squared[k]
            next_v = self.beta_2 * prev_v + (1 - self.beta_2) * grad ** 2
            self.moving_gradient_average_squared[k] = next_v

            m_hat = next_m / (1 - self.beta_1**self.t)
            v_hat = next_v / (1 - self.beta_2**self.t)

            self.model.layers[k] = v - self.alpha * m_hat / (v_hat ** 0.5 + self.eps)

        

class SimpleNeuralNetwork:
    def __init__(self, layer_sizes, random_state=None, device=None, dtype=torch.float32):
        """
        layer_sizes: [input_dim, hidden_dim, ..., hidden_dim, output_dim]
        device: where the arrays live, "cuda" or "cpu" (default: the GPU if there is one)

        torch is only used as a GPU array library here: no autograd, backward is written by hand.

        Every weight matrix lives in self.layers under 'layer_0', 'layer_1', ...
        self.forward_cache and self.gradients use the same keys:
            self.layers['layer_i']         weights of layer i, shape (layer_sizes[i], layer_sizes[i + 1])
            self.forward_cache['layer_i']  the input that went into layer i (for layer_0 this is X)
            self.gradients['layer_i']      gradient of the loss w.r.t. self.layers['layer_i']
        """
        self.n_layers = len(layer_sizes) - 1
        self.rng = np.random.RandomState(random_state)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype
        self.layers = {}
        self.forward_cache = {}
        self.gradients = {}
        self.grad = True
        # How to handle the bias term here?
        for i in range(self.n_layers):
            F_in, F_out = layer_sizes[i], layer_sizes[i + 1]
            if i < self.n_layers - 1:
                # hidden layers feed a ReLU: He initialization (He et al., 2015)
                self.layers[f'layer_{i}'] = self._to_tensor(self.he_initialization(F_in, F_out))
            else:
                # the last layer feeds the softmax: Xavier initialization (Glorot and Bengio, 2010)
                self.layers[f'layer_{i}'] = self._to_tensor(self.xavier_initialization(F_in, F_out))

    def _to_tensor(self, X):
        return torch.as_tensor(X, dtype=self.dtype, device=self.device)

    def he_initialization(self, F_in, F_out):
        return self.rng.normal(0.0, np.sqrt(2 / float(F_in)), size=(F_in, F_out))

    def xavier_initialization(self, F_in, F_out):
        limit = np.sqrt(2 / float(F_in + F_out))
        return self.rng.normal(0.0, limit, size=(F_in, F_out))

    def relu(self, latent):
        return torch.clamp(latent, min=0)
        
    def softmax(self, latent):
        shifted = latent - torch.max(latent, dim=-1, keepdim=True).values
        exp_z = torch.exp(shifted)
        return exp_z / torch.sum(exp_z, dim=-1, keepdim=True)

    def forward(self, X):
        """Compute intermediate activations and predictions."""
        latent = self._to_tensor(X)
        for i in range(self.n_layers):
            # store what goes INTO layer i (post activation of the layer before it)
            if self.grad:
                self.forward_cache[f'layer_{i}'] = latent
            latent = latent @ self.layers[f'layer_{i}']
            if i < self.n_layers - 1:
                latent = self.relu(latent)
        # We don't need to store the pre-softmax output, because of the cancellation
        # in the softmax->cross entropy chain rule
        final = self.softmax(latent)
        if self.grad:
            self.forward_cache['output'] = final
        return final


    def cross_entropy_loss(self, pred, true):
        return float(-torch.sum(self._to_tensor(true) * torch.log(pred + 1e-12)) / pred.shape[0])

    def backward(self, X, y_true, sample_weight=None):
        """Compute gradients by backpropagation.

        sample_weight: optional, shape (batch,). Weight of each example in the loss
        (class-weighted loss: the weight of the example's true class).
        """
        # Another problem: the gradients are overwritten here
        # We should be able to store multiple states before our 'step'

        # Helpful diagram:
        #loss ── dz3 ── da2 ── dz2 ── da1 ── dz1        ← the path (prev_grad / delta)
        #         │             │             │
        #        dW3           dW2           dW1        ← one step off the path at each layer

        # this gets you PAST the softmax
        # Delta is dZ
        delta = (self.forward_cache['output'] - self._to_tensor(y_true)) / X.shape[0]
        if sample_weight is not None:
            # loss is (1/M) sum_m w_m * CE_m, so each row of dZ is scaled by its weight
            delta = delta * self._to_tensor(sample_weight)[:, None]
        # feels strange, because different multiplications in different 
        # batches are summed
        # but batch gradient descent acts as a clip in a way,
        # ensuring that the direction is muted by the average of many
        # different directions
        # so we don't move any which way too drastically
        for i in reversed(range(self.n_layers)):
            # what went into layer i: size (batch, layer_sizes[i])
            activation_from_prev = self.forward_cache[f'layer_{i}']
            # so: we multiply size (dim, batch) * (batch, dim)
            self.gradients[f'layer_{i}'] = activation_from_prev.T @ delta
            if i > 0:
                # In the diagram, this is dA
                # dloss/dactivation from previous
                prev_grad = delta @ self.layers[f'layer_{i}'].T
                # back through the ReLU that produced prev_activation: dA -> dZ
                delta = prev_grad * (activation_from_prev > 0)
