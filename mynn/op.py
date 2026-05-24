from abc import abstractmethod
import numpy as np

class Layer():
    def __init__(self) -> None:
        self.optimizable = True
    
    @abstractmethod
    def forward():
        pass

    @abstractmethod
    def backward():
        pass


class Linear(Layer):
    """
    The linear layer for a neural network. You need to implement the forward function and the backward function.
    """
    def __init__(self, in_dim, out_dim, initialize_method=np.random.normal, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        scale = np.sqrt(2.0 / in_dim)
        self.W = initialize_method(size=(in_dim, out_dim)) * scale
        self.b = np.zeros((1, out_dim))
        self.grads = {'W' : None, 'b' : None}
        self.input = None # Record the input for backward process.

        self.params = {'W' : self.W, 'b' : self.b}

        self.weight_decay = weight_decay # whether using weight decay
        self.weight_decay_lambda = weight_decay_lambda # control the intensity of weight decay
            
    
    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def forward(self, X):
        """
        input: [batch_size, in_dim]
        out: [batch_size, out_dim]
        """
        self.input = X
        return np.dot(X, self.params['W']) + self.params['b']

    def backward(self, grad : np.ndarray):
        """
        input: [batch_size, out_dim] the grad passed by the next layer.
        output: [batch_size, in_dim] the grad to be passed to the previous layer.
        This function also calculates the grads for W and b.
        """
        self.grads['W'] = np.dot(self.input.T, grad)
        self.grads['b'] = np.sum(grad, axis=0, keepdims=True)
        return np.dot(grad, self.params['W'].T)
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}

class conv2D(Layer):
    """
    The 2D convolutional layer. Try to implement it on your own.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, initialize_method=np.random.normal, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)

        scale = np.sqrt(2.0 / (in_channels * self.kernel_size[0] * self.kernel_size[1]))
        self.W = initialize_method(size=(out_channels, in_channels, self.kernel_size[0], self.kernel_size[1])) * scale
        self.b = np.zeros((1, out_channels))
        self.grads = {'W': None, 'b': None}
        self.input = None
        self.x_cols = None

        self.params = {'W': self.W, 'b': self.b}
        self.weight_decay = weight_decay
        self.weight_decay_lambda = weight_decay_lambda

    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def _im2col(self, X):
        batch_size, channels, H, W = X.shape
        k_h, k_w = self.kernel_size
        s_h, s_w = self.stride
        p_h, p_w = self.padding

        X_padded = np.pad(X, ((0, 0), (0, 0), (p_h, p_h), (p_w, p_w)), mode='constant')

        out_h = (H + 2 * p_h - k_h) // s_h + 1
        out_w = (W + 2 * p_w - k_w) // s_w + 1

        from numpy.lib.stride_tricks import sliding_window_view
        windows = sliding_window_view(X_padded, (k_h, k_w), axis=(2, 3))
        windows = windows[:, :, ::s_h, ::s_w, :, :]
        windows = windows[:, :, :out_h, :out_w, :, :]

        cols = windows.transpose(0, 1, 4, 5, 2, 3).reshape(batch_size, channels * k_h * k_w, out_h * out_w)
        return cols, out_h, out_w, X_padded

    def forward(self, X):
        """
        input X: [batch, channels, H, W]
        """
        self.input = X
        batch_size = X.shape[0]
        k_h, k_w = self.kernel_size

        self.x_cols, out_h, out_w, _ = self._im2col(X)

        W_reshaped = self.params['W'].reshape(self.out_channels, -1)
        out = W_reshaped @ self.x_cols
        out = out.reshape(batch_size, self.out_channels, out_h, out_w)
        out += self.params['b'].reshape(1, -1, 1, 1)
        return out

    def backward(self, grads):
        """
        grads : [batch_size, out_channel, new_H, new_W]
        """
        batch_size, _, out_h, out_w = grads.shape
        k_h, k_w = self.kernel_size
        s_h, s_w = self.stride
        p_h, p_w = self.padding

        grad_reshaped = grads.reshape(batch_size, self.out_channels, out_h * out_w)

        W_reshaped = self.params['W'].reshape(self.out_channels, -1)
        self.grads['W'] = (grad_reshaped @ self.x_cols.transpose(0, 2, 1)).sum(axis=0).reshape(self.params['W'].shape)
        self.grads['b'] = grads.sum(axis=(0, 2, 3)).reshape(1, -1)

        grad_cols = W_reshaped.T @ grad_reshaped
        grad_cols = grad_cols.reshape(batch_size, self.in_channels, k_h, k_w, out_h, out_w)

        _, _, H_in, W_in = self.input.shape
        X_padded = np.pad(self.input, ((0, 0), (0, 0), (p_h, p_h), (p_w, p_w)), mode='constant')
        grad_input_padded = np.zeros_like(X_padded)

        for i in range(out_h):
            for j in range(out_w):
                h_start = i * s_h
                w_start = j * s_w
                grad_input_padded[:, :, h_start:h_start + k_h, w_start:w_start + k_w] += grad_cols[:, :, :, :, i, j]

        if p_h > 0 or p_w > 0:
            grad_input = grad_input_padded[:, :, p_h:-p_h, p_w:-p_w]
        else:
            grad_input = grad_input_padded
        return grad_input

    def clear_grad(self):
        self.grads = {'W': None, 'b': None}
        
class Flatten(Layer):
    """
    Flatten layer: reshapes [batch, C, H, W] to [batch, C*H*W].
    """
    def __init__(self):
        super().__init__()
        self.input_shape = None
        self.optimizable = False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input_shape = X.shape
        return X.reshape(X.shape[0], -1)

    def backward(self, grads):
        return grads.reshape(self.input_shape)


class ReLU(Layer):
    """
    An activation layer.
    """
    def __init__(self) -> None:
        super().__init__()
        self.input = None

        self.optimizable =False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input = X
        output = np.where(X<0, 0, X)
        return output
    
    def backward(self, grads):
        assert self.input.shape == grads.shape
        output = np.where(self.input < 0, 0, grads)
        return output

class MultiCrossEntropyLoss(Layer):
    """
    A multi-cross-entropy loss layer, with Softmax layer in it, which could be cancelled by method cancel_softmax
    """
    def __init__(self, model = None, max_classes = 10) -> None:
        super().__init__()
        self.model = model
        self.max_classes = max_classes
        self.has_softmax = True
        self.probs = None
        self.labels = None
        self.grads = None
        self.optimizable = False

    def __call__(self, predicts, labels):
        return self.forward(predicts, labels)

    def forward(self, predicts, labels):
        """
        predicts: [batch_size, D]
        labels : [batch_size, ]
        This function generates the loss.
        """
        self.labels = labels
        batch_size = predicts.shape[0]
        self.probs = softmax(predicts)
        loss = -np.mean(np.log(self.probs[np.arange(batch_size), labels] + 1e-12))
        return loss

    def backward(self):
        batch_size = self.probs.shape[0]
        self.grads = self.probs.copy()
        self.grads[np.arange(batch_size), self.labels] -= 1
        self.grads /= batch_size
        self.model.backward(self.grads)

    def cancel_soft_max(self):
        self.has_softmax = False
        return self
    
class L2Regularization(Layer):
    """
    L2 Reg can act as weight decay that can be implemented in class Linear.
    """
    pass
       
def softmax(X):
    x_max = np.max(X, axis=1, keepdims=True)
    x_exp = np.exp(X - x_max)
    partition = np.sum(x_exp, axis=1, keepdims=True)
    return x_exp / partition