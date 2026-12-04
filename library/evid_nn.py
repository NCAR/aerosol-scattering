import numpy as np
import torch
# import logging
import torch.nn as nn
# import torch.nn.functional as F
from torch.utils.data import Dataset

import datetime
import yaml
import os
import copy

class rescale:
    def __init__(self,min_value,max_value,axes=None,nobias=False):
        self.min_value = min_value
        self.max_value = max_value
        self.gain = 1
        self.bias = 0
        self.nobias = nobias
        if axes is None:
            axes = (0,1)
        self.axes = axes
    def set_scale(self,in_arr):
        min_val = np.min(in_arr,axis=self.axes,keepdims=True)
        max_val = np.max(in_arr,axis=self.axes,keepdims=True)
        if self.nobias:
            self.gain = (max_val-min_val)/(self.max_value - self.min_value)
            self.bias = 0
        else:
            self.gain = (max_val-min_val)/(self.max_value - self.min_value)
            self.bias = 0.5*(min_val+max_val)-0.5*(self.min_value+self.max_value)*self.gain

    def set_config(self,**config_kwargs):
        if 'min_value' in config_kwargs:
            self.min_value = config_kwargs['min_value']
        if 'max_value' in config_kwargs:
            self.max_value = config_kwargs['max_value']
        if 'bias' in config_kwargs:
            self.bias = np.array(config_kwargs['bias'])
        if 'gain' in config_kwargs:
            self.gain = np.array(config_kwargs['gain'])
        if 'nobias' in config_kwargs:
            self.nobias = config_kwargs['nobias']

    def scale(self,in_arr):
        return (in_arr - self.bias)/self.gain

    def unscale(self,in_arr):
        return in_arr*self.gain + self.bias

def shuffle_data(x_arr,y_arr):
    arr_idx = np.arange(x_arr.shape[1])
    arr_idx = np.random.shuffle(arr_idx)
    return x_arr[arr_idx,...], y_arr[arr_idx,...]

class EvidDataset(Dataset):
    def __init__(self, in_data_arr, out_data_arr,
                in_norm_arr=1, out_norm_arr=1,
                in_bias_arr = 0, out_bias_arr = 0,
                dtype=None,device=None):
        """
        a temperature dataset for use in training temperature prediction NN
        """

        if device is not None:
            self.device = device
        else:
            self.device = torch.device("cpu")

        if dtype is not None:
            self.dtype = dtype
        else:
            self.dtype = torch.float

        self.in_data_arr = torch.tensor((in_data_arr-in_bias_arr)/in_norm_arr,dtype=dtype,device=self.device)
        self.out_data_arr = torch.tensor((out_data_arr-out_bias_arr)/out_norm_arr,dtype=dtype,device=self.device).reshape(out_data_arr.shape[0],-1)
        
        self.in_bias_arr = in_bias_arr
        self.out_bias_arr = out_bias_arr
        
        self.in_norm_arr = in_norm_arr
        self.out_norm_arr = out_norm_arr
        

    def __len__(self):
        return self.in_data_arr.shape[0]

    def __getitem__(self, idx):
        
        in_data = self.in_data_arr[idx,...]
        label_data = self.out_data_arr[idx,...]
        
        return in_data, label_data


def batch_loader(dataset, batch_size, shuffle=False):
    """
    DataLoader that fetches each batch with a single tensor index
    (dataset[list_of_indices]) instead of indexing every sample
    individually and collating.  Much faster for in-memory (GPU) tensor
    datasets such as EvidDataset.  Iterates the same way as
    DataLoader(dataset, batch_size=batch_size, shuffle=shuffle).
    """
    from torch.utils.data import DataLoader, BatchSampler, RandomSampler, SequentialSampler
    base_sampler = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
    return DataLoader(dataset, batch_size=None,
                      sampler=BatchSampler(base_sampler, batch_size=batch_size, drop_last=False))


class Evid_dense_net(nn.Module):
    def __init__(self,
                 input_channels=1,
                 layer_lst=None,
                 output_channels=1,
                 output_activation=None,
                 activation = None,
                 device=None,
                 dtype=None,
                 output_bias_channel_cnt=0,
                 ):
        """
        input_channels: int
            number of input channels
        layer_lst: List[int]
            list of the number of dense nodes at each layer
            this effectively sets the number of layers as 
            1 + len(layer_lst) where the additional layer is the
            output layer
        output_channels: int
            number of outputs channels
        output_activation: func
            activation function for the output layer
        activation: func
            activation function for all non-output layers
        device: torch.device
            device the model is run on
        dtype: torch.dtype
            data type used in the model
        output_bias_channel_cnt: int
            sets the number of additional output channels beyond
            what the NN outputs.  This creates parameters for these
            channels which can be updated in the training process.
            The concept is that the mean (and associated epistemic priors)
            might just be a constant across the training set, not inferred
            for each profile.

        """

        super(Evid_dense_net, self).__init__()
        
        if layer_lst is None:
            layer_lst = [128,512,128]
        if output_activation is None:
            output_activation = nn.Identity()
        if activation is None:
            activation = nn.ReLU()

        self.input_channels = input_channels
        self.num_layers = len(layer_lst)
        self.layer_lst = layer_lst
        self.in_layer_lst = [input_channels] + layer_lst
        self.out_layer_lst = layer_lst + [output_channels]
        self.output_channels=output_channels
        self.activation = activation
        self.output_activation = output_activation
        self.output_bias_channel_cnt = output_bias_channel_cnt

        if device is not None:
            self.device = device
        else:
            self.device = torch.device("cpu")

        if dtype is not None:
            self.dtype = dtype
        else:
            self.dtype = torch.float
        
        
        # setup dense net
        dense_lst = []
        for layer_idx,out_features in enumerate(self.out_layer_lst):
            in_features = self.in_layer_lst[layer_idx]
            layer_def = nn.Linear(in_features, out_features,dtype=self.dtype,device=self.device)
            dense_lst.append(layer_def)
            if layer_idx < self.num_layers - 1:
                dense_lst.append(self.activation)
            else:
                dense_lst.append(self.output_activation)
            
            
        self.net = nn.Sequential(*dense_lst)

        if output_bias_channel_cnt > 0:
            self.output_bias = torch.nn.Parameter(0+torch.zeros((1,self.output_channels*self.output_bias_channel_cnt),dtype=self.dtype,device=self.device))
            self.forward_fnc = self.forward_bias
        else:
            self.forward_fnc = self.forward_nobias
        
    def forward_nobias(self,input_data):
        return self.net(input_data)
    
    def forward_bias(self,input_data):
        net_out = self.net(input_data)
        const_out = self.output_bias.repeat(net_out.shape[0],1)
        return torch.cat([net_out,const_out],dim=-1)
    
    def forward(self,input_data):
        return self.forward_fnc(input_data)
    

def gauss_legendre_01(n, dtype=None, device=None):
    """
    Gauss-Legendre nodes and log-weights for integration over [0,1].
    returns (x, log_w), each of shape (n,)
    """
    x, w = np.polynomial.legendre.leggauss(n)
    return (torch.tensor((x+1)/2, dtype=dtype, device=device),
            torch.tensor(np.log(w/2), dtype=dtype, device=device))


def poly_model_kwargs(model_conf):
    """
    PolyPDF_dense_net keyword arguments for the PDF basis and normalization
    read from a model config dict (conf['model']).  Missing keys give the
    legacy behavior, so configs of models trained before these options
    existed reproduce the original model.
    """
    return dict(basis=model_conf.get('basis', 'legacy'),
                quadrature=model_conf.get('quadrature', 'riemann'),
                quad_count=model_conf.get('quad_count', 200))


class _LogPartition(torch.autograd.Function):
    """
    log( sum_{a,b} w1[a] w2[b] exp(P[a,b]) ) for P = A1 @ C @ A2.T, per batch
    element, i.e. a separable 2D quadrature of exp(P) with nodes encoded in
    A1, A2 and log-weights logw1, logw2.

    The (B x n1 x n2) grid is never stored for the backward pass.  Forward and
    backward loop over the batch in chunks and recompute the grid, so peak
    memory is ~chunk*n1*n2 regardless of batch size.

    d/dC = A1.T @ softmax(P + logw1 + logw2) @ A2
    """
    @staticmethod
    def forward(ctx, fit_coef, A1, A2, logw1, logw2, k1, k2, chunk):
        coef_mat = fit_coef.reshape(-1, k1, k2)
        logw = logw1.reshape(-1, 1) + logw2.reshape(1, -1)
        out = torch.empty(coef_mat.shape[0], dtype=fit_coef.dtype, device=fit_coef.device)
        for s in range(0, coef_mat.shape[0], chunk):
            grid = A1 @ coef_mat[s:s+chunk] @ A2.T + logw
            out[s:s+chunk] = torch.logsumexp(grid.flatten(1), dim=1)
        ctx.save_for_backward(fit_coef, A1, A2, logw)
        ctx.k1, ctx.k2, ctx.chunk = k1, k2, chunk
        return out

    @staticmethod
    def backward(ctx, grad_out):
        fit_coef, A1, A2, logw = ctx.saved_tensors
        coef_mat = fit_coef.reshape(-1, ctx.k1, ctx.k2)
        grad = torch.empty_like(coef_mat)
        for s in range(0, coef_mat.shape[0], ctx.chunk):
            grid = A1 @ coef_mat[s:s+ctx.chunk] @ A2.T + logw
            w = torch.softmax(grid.flatten(1), dim=1).view_as(grid)
            grad[s:s+ctx.chunk] = (A1.T @ w @ A2) * grad_out[s:s+ctx.chunk].reshape(-1, 1, 1)
        return grad.reshape(fit_coef.shape), None, None, None, None, None, None, None


class PolyPDF_dense_net(nn.Module):
    def __init__(self,
                 input_channels=1,
                 layer_lst=None,
                 output_channels=1,
                 polynomial_order=None,
                 output_activation=None,
                 activation = None,
                 device=None,
                 dtype=None,
                 int_count=1000,
                 int_chunk_elements=2**26,
                 basis='legacy',
                 quadrature='riemann',
                 quad_count=200,
                 ):
        """
        input_channels: int
            number of input channels
        layer_lst: List[int]
            list of the number of dense nodes at each layer
            this effectively sets the number of layers as
            1 + len(layer_lst) where the additional layer is the
            output layer
        output_channels: int
            number of outputs channels
        polynomial_order: List[int]
            list of PDF polynomial order for each output channel
        output_activation: func
            activation function for the output layer
        activation: func
            activation function for all non-output layers
        device: torch.device
            device the model is run on
        dtype: torch.dtype
            data type used in the model
        int_count: int
            number of points per axis of the uniform output grid (output_pdf).
            With quadrature='riemann' it is also the integration grid.
        int_chunk_elements: int
            max number of integration grid values (batch x n^2)
            evaluated at once for the normalizing integral.  Bounds memory
            use; default 2**26 (0.5 GB in float64).
        basis: str
            'legacy' (default; models trained before this option existed):
                Chebyshev polynomials of y on [0,1] evaluated via monomials.
            'chebyshev': T_k(2y-1) on [-1,1] via the three-term recurrence
                (better conditioned).
        quadrature: str
            'riemann' (default, legacy): normalize with a Riemann sum on the
                int_count x int_count uniform grid.
            'gauss_legendre': normalize with quad_count x quad_count
                Gauss-Legendre nodes.
        quad_count: int
            Gauss-Legendre nodes per axis (used when quadrature='gauss_legendre').

        """

        import polynomial as p

        super(PolyPDF_dense_net, self).__init__()
        
        if layer_lst is None:
            layer_lst = [128,512,128]
        if output_activation is None:
            output_activation = nn.Identity()
        if activation is None:
            activation = nn.ReLU()
        if polynomial_order is None:
            polynomial_order = output_channels*[5,]

        

        self.input_channels = input_channels
        self.num_layers = len(layer_lst)
        self.layer_lst = layer_lst
        self.in_layer_lst = [input_channels] + layer_lst
        # self.out_layer_lst = layer_lst + [output_channels]
        self.output_channels=output_channels
        self.activation = activation
        self.output_activation = output_activation

        self.int_count = int_count

        if device is not None:
            self.device = device
        else:
            self.device = torch.device("cpu")

        if dtype is not None:
            self.dtype = dtype
        else:
            self.dtype = torch.float
        
        self.order1 = polynomial_order[0]
        self.order2 = polynomial_order[1]
        
        self.pow1 = torch.arange(0,self.order1+1,device=device,dtype=dtype).reshape(1,-1)
        self.pow2 = torch.arange(0,self.order2+1,device=device,dtype=dtype).reshape(1,-1)
        self.chmat1 = p.chebyshev_poly(self.order1,device=device,dtype=dtype)
        self.chmat2 = p.chebyshev_poly(self.order2,device=device,dtype=dtype)

        if basis not in ('legacy', 'chebyshev'):
            raise ValueError(f"unknown basis '{basis}'")
        if quadrature not in ('riemann', 'gauss_legendre'):
            raise ValueError(f"unknown quadrature '{quadrature}'")
        self.basis = basis
        self.quadrature = quadrature
        self.quad_count = quad_count

        # Uniform output grid on [0,1] used by output_pdf (and downstream CDF /
        # percentile analysis).  With quadrature='riemann' it is also the
        # integration grid for the normalization.
        self.x_int = torch.linspace(0,1,self.int_count,dtype=dtype,device=device) # integration axis in 1 dimension
        self.dx_int = torch.mean(torch.diff(self.x_int))
        # The 2D grid is a tensor product of 1D axes and the basis is separable,
        # so the polynomial on a grid is evaluated as
        #     P_grid = A1 @ C @ A2.T
        # with A1 (n x order1+1), A2 (n x order2+1) and C the coefficients
        # reshaped to (order1+1 x order2+1).  This avoids storing the full
        # (n^2 x (order1+1)(order2+1)) mesh basis matrix.
        self.A1_int = self.basis_1d(self.x_int, 1)
        self.A2_int = self.basis_1d(self.x_int, 2)

        # nodes and log-weights for the normalizing integral over [0,1]^2
        if quadrature == 'riemann':
            # legacy: sum over the uniform grid times dx^2
            self.A1_quad, self.A2_quad = self.A1_int, self.A2_int
            self.logw_quad = torch.log(self.dx_int)*torch.ones(self.int_count,dtype=dtype,device=device)
        else:
            x_q, logw_q = gauss_legendre_01(quad_count, dtype=dtype, device=device)
            self.A1_quad = self.basis_1d(x_q, 1)
            self.A2_quad = self.basis_1d(x_q, 2)
            self.logw_quad = logw_q

        # max number of grid elements (batch x n^2) held in memory at once
        # when computing the normalizing integral.  Bounds GPU memory independent
        # of batch size.
        self.int_chunk_elements = int_chunk_elements

        self.out_layer_lst = layer_lst + [(self.order1+1)*(self.order2+1)]

        
        # setup dense net
        dense_lst = []
        for layer_idx,out_features in enumerate(self.out_layer_lst):
            in_features = self.in_layer_lst[layer_idx]
            layer_def = nn.Linear(in_features, out_features,dtype=self.dtype,device=self.device)
            dense_lst.append(layer_def)
            if layer_idx < self.num_layers - 1:
                dense_lst.append(self.activation)
            else:
                dense_lst.append(self.output_activation)
            
            
        self.net = nn.Sequential(*dense_lst)
        
    def fpoly(self,fit_coef,x):
        """
        calculate the polynomial function for
        fit_coef and array of values of x
        """
        xc = self.ch_poly_vector(x)
        
        return torch.sum(fit_coef*xc,dim=1)
    
    def basis_1d(self,x,dim):
        """
        evaluate the 1D basis functions for output dimension dim (1 or 2)
        at points x in [0,1].  Returns (len(x) x order+1).

        basis='legacy': Chebyshev polynomials of x on [0,1], evaluated through
            monomials ([1, x, ..., x^N] @ coefficient matrix).  Kept so models
            trained with it evaluate identically.
        basis='chebyshev': Chebyshev polynomials T_k(t) with t = 2x-1 on their
            natural domain [-1,1], evaluated with the stable three-term recurrence.
        """
        order = self.order1 if dim == 1 else self.order2
        x = x.reshape(-1)
        if self.basis == 'legacy':
            pw, chmat = (self.pow1, self.chmat1) if dim == 1 else (self.pow2, self.chmat2)
            return (x.reshape(-1,1)**pw) @ chmat
        t = 2*x - 1
        T = [torch.ones_like(t), t]
        for _ in range(2, order+1):
            T.append(2*t*T[-1] - T[-2])
        return torch.stack(T[:order+1], dim=1)

    def ch_poly_vector(self,x):
        """
        calculates the chebyshev polynomial vector
        for a set of x values
        """
        x1c = self.basis_1d(x[:,0], 1)
        x2c = self.basis_1d(x[:,1], 2)

        xc = torch.einsum('bi,bj->bij', x1c, x2c).view(x.shape[0], -1)
        return xc
    
    def fpdf(self,fit_coef,x):
        return torch.exp(self.fpoly(fit_coef,x) - self.log_fpdf_integral(fit_coef))

    def fpdf_nll(self,fit_coef,x):
        return self.log_fpdf_integral(fit_coef) - self.fpoly(fit_coef,x)

    def poly_grid(self,fit_coef):
        """
        evaluate the polynomial on the 2D integration grid
        fit_coef is (B x N) with N = (order1+1)*(order2+1)
        returns (B x int_count x int_count) where the second
        dimension corresponds to output 1 and the third to output 2
        """
        coef_mat = fit_coef.reshape(-1,self.order1+1,self.order2+1)
        return self.A1_int @ coef_mat @ self.A2_int.T

    def output_pdf(self,input_data):
        fit_coef = self.net(input_data)
        log_int = self.log_fpdf_integral(fit_coef).reshape(-1,1,1)
        return torch.exp(self.poly_grid(fit_coef) - log_int)

    def log_fpdf_integral(self,fit_coef):
        """
        log of the numerically estimated integral of the
        exp-polynomial fitting function over [0,1]^2, using the
        model's quadrature (Riemann sum on the int_count grid or
        Gauss-Legendre with quad_count nodes per axis), computed
        with logsumexp in memory-bounded chunks.
        fit_coef is (B x N)
        returns (B,)
        """
        return self._log_integral(fit_coef, self.A1_quad, self.A2_quad, self.logw_quad, self.logw_quad)

    def _log_integral(self, fit_coef, A1, A2, logw1, logw2):
        chunk = max(1, self.int_chunk_elements // (A1.shape[0]*A2.shape[0]))
        return _LogPartition.apply(fit_coef, A1, A2, logw1, logw2,
                                   self.order1+1, self.order2+1, chunk)

    def normalization_error(self, input_data, ref_count=2000):
        """
        check the accuracy of the normalizing integral used in training by
        comparing log Z from the model's quadrature to a fine Gauss-Legendre
        reference with ref_count nodes per axis.

        A fixed quadrature can be exploited by very sharp PDFs (peaks between
        nodes), so run this on representative inputs after training.

        returns np.ndarray of |log Z_model - log Z_ref| for each input
        (equal to the absolute error in NLL / log density).
        """
        with torch.no_grad():
            fit_coef = self.net(input_data)
            x_r, logw_r = gauss_legendre_01(ref_count, dtype=fit_coef.dtype, device=fit_coef.device)
            ref = self._log_integral(fit_coef, self.basis_1d(x_r,1), self.basis_1d(x_r,2), logw_r, logw_r)
            return (self.log_fpdf_integral(fit_coef) - ref).abs().cpu().numpy()

    def fpdf_integral(self,fit_coef):
        """
        numerically estimate the integral of the
        exp-polynomial fitting function
        for batch dimension B, polynomial dimension N (includes cross terms)
        fit_coef is (B x N)
        """
        return torch.exp(self.log_fpdf_integral(fit_coef))
    
    def forward_coef(self,input_data):
        """
        this only calculates the fit coefficients
        """
        fit_coef = self.net(input_data)

        return fit_coef
    
    def forward(self,input_data,y,reduction='sum'):
        """
        use this to calculate the loss
        by calculating the polynomial
        for explicit values of y.
        It is assumed that the y values
        correspond with the input_data

        reduction: str
            'sum' (default, legacy behavior): sum of NLL over the batch
            'mean': mean NLL per sample (independent of batch size)
            'none': per-sample NLL tensor of shape (B,)
        """
        fit_coef = self.net(input_data)

        # loss = -torch.log(self.fpdf(fit_coef,y))
        loss = self.fpdf_nll(fit_coef,y)

        if reduction == 'sum':
            return torch.sum(loss)
        elif reduction == 'mean':
            return torch.mean(loss)
        elif reduction == 'none':
            return loss
        else:
            raise ValueError(f"unknown reduction '{reduction}'")
    

def save_poly_nn_model(model,path=None,
                          x_scaler=None,
                          y_scaler=None,
                          conf=None,
                          input_str_lst=None,
                          output_str_lst=None,
                          initial_model="None",
                          name_str="",
                          ):
    """
    saves the model state for 
    polynomial fitting dense net.  The state is saved
    to a .pt file while the model config
    is saved to a yaml
    """
    time_str = datetime.datetime.now().strftime('%Y%m%dT%H%M%S')
    
    save_yaml_file = "_".join([name_str,time_str])+"_poly_nn_model_config.yaml"
    save_model_file = "_".join([name_str,time_str])+"_model_state.pt"
    
    if path is None:
        path = os.path.abspath(__file__+'/../../models/')
    save_dct = copy.deepcopy(conf)
    save_dct['save_model'] = {}
    save_dct['save_model']['output_channels'] = model.output_channels
    save_dct['save_model']['input_channels'] = model.input_channels
    save_dct['layer_lst'] = model.layer_lst
    save_dct['save_model']['initial_model'] = initial_model  # the pre-trained model version used to train this one

    if input_str_lst is not None:
        save_dct['save_model']['input_str_lst'] = input_str_lst

    if output_str_lst is not None:
        save_dct['save_model']['output_str_lst'] = output_str_lst

    if 'training_input_noise' in conf['data']:
        if isinstance(conf['data']['training_input_noise'],np.ndarray) or torch.is_tensor(conf['data']['training_input_noise']):
            save_dct['data']['training_input_noise'] = conf['data']['training_input_noise'].tolist()


    save_dct['save_model']['x_scaler'] = {}
    if x_scaler is None:
        save_dct['save_model']['x_scaler']['gain'] = [1,]
        save_dct['save_model']['x_scaler']['bias'] = [0,]
        save_dct['save_model']['x_scaler']['min_value'] = 0
        save_dct['save_model']['x_scaler']['max_value'] = 1
        save_dct['save_model']['x_scaler']['nobias'] = False
    else:
        if isinstance(x_scaler.gain,np.ndarray):
            save_dct['save_model']['x_scaler']['gain'] = x_scaler.gain.tolist()
        else:
            save_dct['save_model']['x_scaler']['gain'] = [x_scaler.gain,]
        if isinstance(x_scaler.bias,np.ndarray):
            save_dct['save_model']['x_scaler']['bias'] = x_scaler.bias.tolist()
        else:
            save_dct['save_model']['x_scaler']['bias'] = [x_scaler.bias,]

        save_dct['save_model']['x_scaler']['min_value'] = x_scaler.min_value
        save_dct['save_model']['x_scaler']['max_value'] = x_scaler.max_value
        save_dct['save_model']['x_scaler']['nobias'] = x_scaler.nobias

    save_dct['save_model']['y_scaler'] = {}
    if y_scaler is None:
        save_dct['save_model']['y_scaler']['gain'] = [1,]
        save_dct['save_model']['y_scaler']['bias'] = [0,]
        save_dct['save_model']['y_scaler']['min_value'] = 0
        save_dct['save_model']['y_scaler']['max_value'] = 1
        save_dct['save_model']['y_scaler']['nobias'] = False
    else:
        if isinstance(y_scaler.gain,np.ndarray):
            save_dct['save_model']['y_scaler']['gain'] = y_scaler.gain.tolist()
        else:
            save_dct['save_model']['y_scaler']['gain'] = [y_scaler.gain,]
        if isinstance(y_scaler.bias,np.ndarray):
            save_dct['save_model']['y_scaler']['bias'] = y_scaler.bias.tolist()  # this should always be zero
        else:
            save_dct['save_model']['y_scaler']['bias'] = [y_scaler.bias,]
        save_dct['save_model']['y_scaler']['min_value'] = y_scaler.min_value
        save_dct['save_model']['y_scaler']['max_value'] = y_scaler.max_value
        save_dct['save_model']['y_scaler']['nobias'] = y_scaler.nobias
    
    
    # save configuration information
    with open(os.path.join(path,save_yaml_file), 'w') as outfile:
        yaml.dump(save_dct, outfile, sort_keys=False)
        
    print("saving "+save_model_file+" to")
    print(path)
    # save the model state
    torch.save(model.state_dict(), os.path.join(path,save_model_file))
    print("done")

def load_poly_nn_model(time_str,name_str="",path=None,dtype=None,device=None):
    
    if path is None:
        path = os.path.abspath(__file__+'/../../models/')

    if device is None:
        device = torch.device("cpu")

    print("loading model from ")
    print(path)

    save_yaml_file = "_".join([name_str,time_str])+"_poly_nn_model_config.yaml"
    save_model_file = "_".join([name_str,time_str])+"_model_state.pt"
    
    save_dct = {}
    with open(os.path.join(path,save_yaml_file), "r") as r:
        save_dct = yaml.safe_load(r)

    if dtype is None:
        if save_dct['model']['dtype'] == 'float64':
            dtype = torch.float64
        elif save_dct['model']['dtype'] == 'float32':
            dtype = torch.float32
        else:
            dtype = torch.float
        
    layer_lst = [save_dct['model']['layer_nodes'],]*save_dct['model']['layer_count']
    polynomial_order = [save_dct['model']['polynomial_order_1'], save_dct['model']['polynomial_order_2']]
    # I have skipped dealing with activation functions for now
    # TODO activations need to be implemented
    model = PolyPDF_dense_net(input_channels=save_dct['save_model']['input_channels'],
                                layer_lst=layer_lst,
                                output_channels=save_dct['save_model']['output_channels'],
                                polynomial_order=polynomial_order,
                                dtype=dtype,device=device,
                                int_count=save_dct['model']['int_count'],
                                **poly_model_kwargs(save_dct['model']))
    
    # map_location lets GPU-trained models load on CPU-only machines
    model.load_state_dict(torch.load(os.path.join(path,save_model_file),map_location=device))
    model.eval()
    return save_dct, model