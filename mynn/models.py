from .op import *
import pickle

class Model_MLP(Layer):
    """
    A model with linear layers. We provied you with this example about a structure of a model.
    """
    def __init__(self, size_list=None, act_func=None, lambda_list=None):
        self.size_list = size_list
        self.act_func = act_func

        if size_list is not None and act_func is not None:
            self.layers = []
            for i in range(len(size_list) - 1):
                layer = Linear(in_dim=size_list[i], out_dim=size_list[i + 1])
                if lambda_list is not None:
                    layer.weight_decay = True
                    layer.weight_decay_lambda = lambda_list[i]
                if act_func == 'Logistic':
                    raise NotImplementedError
                elif act_func == 'ReLU':
                    layer_f = ReLU()
                self.layers.append(layer)
                if i < len(size_list) - 2:
                    self.layers.append(layer_f)

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        assert self.size_list is not None and self.act_func is not None, 'Model has not initialized yet. Use model.load_model to load a model or create a new model with size_list and act_func offered.'
        outputs = X
        for layer in self.layers:
            outputs = layer(outputs)
        return outputs

    def backward(self, loss_grad):
        grads = loss_grad
        for layer in reversed(self.layers):
            grads = layer.backward(grads)
        return grads

    def load_model(self, param_list):
        with open(param_list, 'rb') as f:
            param_list = pickle.load(f)
        self.size_list = param_list[0]
        self.act_func = param_list[1]

        for i in range(len(self.size_list) - 1):
            self.layers = []
            for i in range(len(self.size_list) - 1):
                layer = Linear(in_dim=self.size_list[i], out_dim=self.size_list[i + 1])
                layer.W = param_list[i + 2]['W']
                layer.b = param_list[i + 2]['b']
                layer.params['W'] = layer.W
                layer.params['b'] = layer.b
                layer.weight_decay = param_list[i + 2]['weight_decay']
                layer.weight_decay_lambda = param_list[i+2]['lambda']
                if self.act_func == 'Logistic':
                    raise NotImplemented
                elif self.act_func == 'ReLU':
                    layer_f = ReLU()
                self.layers.append(layer)
                if i < len(self.size_list) - 2:
                    self.layers.append(layer_f)
        
    def save_model(self, save_path):
        param_list = [self.size_list, self.act_func]
        for layer in self.layers:
            if layer.optimizable:
                param_list.append({'W' : layer.params['W'], 'b' : layer.params['b'], 'weight_decay' : layer.weight_decay, 'lambda' : layer.weight_decay_lambda})
        
        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)
        

class Model_CNN(Layer):
    """
    A model with conv2D layers. Implement it using the operators you have written in op.py
    """
    def __init__(self, config=None):
        self.config = config
        self.seq_layers = []  # all layers in order for forward/backward
        self.layers = []      # optimizable layers only (for optimizer)
        self.conv_part_end = 0  # index marking end of conv part in seq_layers
        if config is not None:
            self._build(config)

    def _build(self, config):
        self.seq_layers = []
        self.layers = []
        for item in config:
            layer_type = item['type']
            if layer_type == 'conv2D':
                kwargs = {k: v for k, v in item.items() if k != 'type'}
                layer = conv2D(**kwargs)
                self.seq_layers.append(layer)
                self.layers.append(layer)
            elif layer_type == 'ReLU':
                layer = ReLU()
                self.seq_layers.append(layer)
            elif layer_type == 'Flatten':
                layer = Flatten()
                self.seq_layers.append(layer)
            elif layer_type == 'Linear':
                kwargs = {k: v for k, v in item.items() if k != 'type'}
                layer = Linear(**kwargs)
                self.seq_layers.append(layer)
                self.layers.append(layer)

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        assert self.config is not None, 'Model has not initialized yet.'
        batch_size = X.shape[0]
        h = X.reshape(batch_size, 1, 28, 28)
        for layer in self.seq_layers:
            h = layer(h)
        return h

    def backward(self, loss_grad):
        grads = loss_grad
        for layer in reversed(self.seq_layers):
            grads = layer.backward(grads)
        return grads

    def load_model(self, param_list):
        with open(param_list, 'rb') as f:
            params = pickle.load(f)
        self.config = params['config']
        self._build(self.config)
        param_idx = 0
        for layer in self.layers:
            p = params['layer_params'][param_idx]
            layer.W = p['W']
            layer.b = p['b']
            layer.params['W'] = layer.W
            layer.params['b'] = layer.b
            layer.weight_decay = p.get('weight_decay', False)
            layer.weight_decay_lambda = p.get('lambda', 1e-8)
            param_idx += 1

    def save_model(self, save_path):
        params = {'config': self.config, 'layer_params': []}
        for layer in self.layers:
            params['layer_params'].append({
                'W': layer.params['W'],
                'b': layer.params['b'],
                'weight_decay': layer.weight_decay,
                'lambda': layer.weight_decay_lambda
            })
        with open(save_path, 'wb') as f:
            pickle.dump(params, f)