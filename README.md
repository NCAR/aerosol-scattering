# aerosol-scattering
Analysis of aerosol scattering characteristics and how they project onto Lidar data

# Hyper parameter optimize the model
To run echo-opt on casper use scripts in
`sh scripts/casper/bash/run_echo.bash`
Make sure config files for both the model and hyper parameter have the same save directories.
These config files are in the `run_echo.bash` script and are typically
```
polynn_model_config.yml
```
and
```
cached_hyper.yml
```
After the optimization is finished, I copy the best hyper parameter config from the echo save directory to this repo using something like this:
```
cp best.yml ~/Python/aerosol-scattering/config/echo/best_beta1_alpha1_532_r_eff_all_index.yml
```
The second file name has a tag that is typically the name of the echo directory.

I then train the model using the notebook and by referencing the `best*.yml` file mentioned above.  Skip all the way to the `Train using Trainer Class` section.  No need to run anything above it.
```
scripts/casper/TrainPolyPDFNN.ipynb
```
make sure to save the result under the `Save the trained model` subheading and make note of the save tag which can be referenced in other evaluation notebooks and python scripts.

# Model results analysis
To analyze data from models, set the models, evaluation dataset and noise multipliers in
```
scripts/casper/eval_config/evaluate_model.yml
```
then submit a job using
```
qsub scripts/casper/pbs/run_gpu_model_eval
```
For each model and noise multiplier k, the evaluation inputs get observation noise of
k times the model's training noise (`train_noise_frac`), and the script writes to `save_path`:
- `full_aggregate_analysis_<model>_<dataset>_noise<k>x.nc`: per-sample percentile intervals,
  medians, centroids, PIT values and joint HPD levels
- `calibration_summary_<model>_<dataset>.nc`: calibration (interval coverage, spread factor,
  bias) and accuracy (bias and error factors, interval widths in physical units) vs noise multiplier
- `histogram_data_<model>.nc`: scaled train+valid+test inputs/labels for histogram analysis

A readable calibration summary is also printed to the job log.


# Transfer to linux share
Transfer post analysis:
```
rsync -avh -e ssh /glade/derecho/scratch/mhayman/aerosol_poly_nn/output_analysis/ mhayman@gurgle.eol.ucar.edu:/scr/tmp/mhayman/aerosol_poly_nn/output_analysis/
```

Tranfer model
```
rsync -avh -e ssh $HOME/Python/aerosol-scattering/models/ mhayman@gurgle.eol.ucar.edu:/scr/tmp/mhayman/aerosol_poly_nn/models/
```

Training data
```
rsync -avh -e ssh /glade/derecho/scratch/mhayman/aerosol/datasets/  mhayman@gurgle.eol.ucar.edu:/scr/tmp/mhayman/aerosol_poly_nn/datasets/
```

Moving everything to `eol- breeze`
```
rsync -avh -e -r /scr/tmp/mhayman/aerosol_poly_nn/ /export/breeze1/mhayman/aerosol_poly_nn/
```