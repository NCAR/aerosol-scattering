"""
Train the final PolyPDF model from a best-hyperparameter config and save it to models/.

Batch version of the "Train using Trainer Class" -> "Save the trained model" cells
in TrainPolyPDFNN.ipynb.

    python train_final_model.py -c ../../config/echo/best_rev_beta3_alpha2_r_eff_all_index.yml

or submit with  qsub pbs/run_gpu_train  (edit the config there).

The model is saved as models/<name>_<timestamp>_{model_state.pt,poly_nn_model_config.yaml};
use the printed timestamp in eval_config/evaluate_model.yml.
"""
from argparse import ArgumentParser
import logging
import os
import sys

import numpy as np
import torch
import xarray as xr
import yaml
from torch.cuda.amp import GradScaler

lib_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'library'))
if lib_dir not in sys.path:
    sys.path.append(lib_dir)
from seed import seed_everything
import evid_nn
from trainerlib import Trainer
import data


def train(conf, device):
    dtype = {'float32': torch.float32, 'float64': torch.float64}.get(conf['model']['dtype'], torch.float)
    seed_everything(conf.get('seed', 1000))

    # ---- data ----
    ds = xr.open_dataset(os.path.join(conf['data']['data_path'], conf['data']['data_file']))
    train_input_arr, train_label_arr, input_str_lst, output_str_lst, input_frac_uncertainty = \
        data.build_training_array(ds, conf)

    x_scaler = evid_nn.rescale(0, 1, axes=(0,))
    # map the training label range to [margin, 1-margin] of the PDF domain
    label_margin = conf['data'].get('label_margin', 0.0)
    y_scaler = evid_nn.rescale(label_margin, 1 - label_margin, axes=(0,))
    x_scaler.set_scale(np.log(train_input_arr.values))
    y_scaler.set_scale(np.log(train_label_arr.values))

    training_input_noise = np.log(1 + np.array(input_frac_uncertainty)[np.newaxis, :]) / x_scaler.gain
    conf['data']['training_input_noise'] = torch.tensor(training_input_noise, dtype=dtype, device=device)

    valid_ds = xr.open_dataset(os.path.join(conf['data']['valid_data_path'], conf['data']['valid_data_file']))
    valid_input_arr, valid_label_arr, _, _, _ = data.build_training_array(valid_ds, conf)

    x_train = x_scaler.scale(np.log(train_input_arr.values))
    y_train = y_scaler.scale(np.log(train_label_arr.values))
    x_valid = x_scaler.scale(np.log(valid_input_arr.values))
    y_valid = y_scaler.scale(np.log(valid_label_arr.values))
    # fixed, seeded validation noise (same as used in the hyperparameter search)
    x_valid, y_valid = data.fixed_noise_validation_set(x_valid, y_valid, conf, x_scaler.gain)
    logging.info(f'inputs: {input_str_lst}  outputs: {output_str_lst}')
    logging.info(f'training samples: {x_train.shape[0]}  validation samples: {x_valid.shape[0]}')

    cond_args = conf['data']['cond_args']
    train_dataset = evid_nn.EvidDataset(x_train, y_train, dtype=dtype, device=device, **cond_args)
    valid_dataset = evid_nn.EvidDataset(x_valid, y_valid, dtype=dtype, device=device, **cond_args)
    batch_size = conf['data']['batch_size']
    train_dataloader = evid_nn.batch_loader(train_dataset, batch_size, shuffle=True)
    valid_dataloader = evid_nn.batch_loader(valid_dataset, batch_size, shuffle=False)

    # ---- model ----
    model = evid_nn.PolyPDF_dense_net(input_channels=x_train.shape[1],
                                      layer_lst=[conf['model']['layer_nodes']] * conf['model']['layer_count'],
                                      output_channels=y_train.shape[1],
                                      polynomial_order=[conf['model']['polynomial_order_1'],
                                                        conf['model']['polynomial_order_2']],
                                      dtype=dtype, device=device,
                                      int_count=conf['model']['int_count'],
                                      **evid_nn.poly_model_kwargs(conf['model']))
    model.to(device)

    tc = conf['trainer']
    optimizer = torch.optim.Adam(model.parameters(), lr=tc['learning_rate'], amsgrad=False)
    scaler = GradScaler(enabled=tc['amp'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=tc['scheduler']['factor'], patience=tc['scheduler']['patience'],
        threshold=tc['scheduler']['threshold'], threshold_mode='abs', min_lr=tc['scheduler']['min_lr'])

    # ---- train ----
    trainer = Trainer(model, 0, module=False)
    result = trainer.fit(conf, train_dataloader, valid_dataloader, optimizer, scaler, scheduler, trial=False)
    logging.info(f'best epoch result: {result}')

    # ---- normalization check (quadrature accuracy of log Z) ----
    model.eval()
    idx = np.random.default_rng(0).choice(x_valid.shape[0], size=min(500, x_valid.shape[0]), replace=False)
    norm_err = model.normalization_error(torch.tensor(x_valid[idx], dtype=dtype, device=device), ref_count=2000)
    logging.info(f'|log Z error| median {np.median(norm_err):.1e}, p99 {np.quantile(norm_err, 0.99):.1e}, '
                 f'max {norm_err.max():.1e}')

    return model, trainer, x_scaler, y_scaler, input_str_lst, output_str_lst


def main():
    parser = ArgumentParser(description='Train and save the final PolyPDF model from a best-hyperparameter config')
    parser.add_argument('-c', dest='config', required=True, help='model config (e.g. config/echo/best_*.yml)')
    parser.add_argument('--save-loc', default=None,
                        help='directory for checkpoints and training_log.csv (default: save_loc in the config, '
                             'so parallel jobs with different configs do not share checkpoint files)')
    parser.add_argument('--name', default='hyper_best', help='name prefix of the saved model files')
    parser.add_argument('--model-path', default=None, help='directory to save the model (default <repo>/models)')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(name)s:%(message)s', stream=sys.stdout)

    with open(args.config) as cf:
        conf = yaml.load(cf, Loader=yaml.FullLoader)
    if args.save_loc is not None:
        conf['save_loc'] = args.save_loc
    elif not conf.get('save_loc'):
        conf['save_loc'] = '/glade/derecho/scratch/mhayman/aerosol_poly_nn/training/'
    os.makedirs(conf['save_loc'], exist_ok=True)

    device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(0)
    logging.info(f'config {args.config}  device {device}  save_loc {conf["save_loc"]}')

    model, trainer, x_scaler, y_scaler, input_str_lst, output_str_lst = train(conf, device)

    evid_nn.save_poly_nn_model(model, path=args.model_path, x_scaler=x_scaler, y_scaler=y_scaler, conf=conf,
                               input_str_lst=input_str_lst, output_str_lst=output_str_lst, name_str=args.name)
    model_path = args.model_path or os.path.join(os.path.dirname(lib_dir), 'models')
    saved = sorted(f for f in os.listdir(model_path) if f.startswith(args.name + '_') and f.endswith('_model_state.pt'))
    logging.info(f'saved model: {os.path.join(model_path, saved[-1])}')
    logging.info(f'model timestamp for evaluate_model.yml: {saved[-1][len(args.name) + 1:-len("_model_state.pt")]}')


if __name__ == '__main__':
    main()
