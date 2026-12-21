# Physics-guided multi-agent yaw control with energy gain prediction under dynamic inflow

A shared graph policy coordinates nine independently actuated turbines. A ridge regression model uses recent measurements from the front row to predict the farm energy difference between continuous coordination and local wind tracking over the next 900 s.

## Models and training

* [Yaw policy](training/README.md). The soft actor–critic learner trains a single shared actor. The three sets of final actor weights correspond to independent initializations of the same architecture. Evaluate each instance separately.
* [Energy gain predictor](activation/README.md). The fitted predictor includes the feature means, standard deviations, intercept and regression coefficients. The fitting program accepts paired energy labels or time series of turbine power.

## Use

Install Python 3.10 or later, NumPy and PyTorch. Run these commands from the repository root for the training and prediction interfaces.

~~~sh
python -m training.train --help
python -m activation.fit --help
python -m activation.selector --help
~~~

At the end of warm-up, predicted-gain activation selects coordination when the predicted gain is positive. Otherwise, each turbine follows its local wind reference. The selected controller updates all nine targets every 30 s. Turbine measurements arrive with a 15 s delay. The yaw actuator tracks each target at up to 0.30 degrees per second.

## Training data

The [dataset](dataset/) contains three chronological collections of paired simulated episodes and the 96 calibration histories used to fit the energy gain predictor. To train on the recorded episodes or fit the predictor from the repository root, run

~~~sh
python -m training.train --episodes dataset/episodes_83 --seed 83 --output trained_83.npz
python -m activation.fit --table dataset/calibration.csv --output fitted_model.json
~~~

Use the same initialization number in the episode directory name and the seed argument. For new closed-loop collection, the caller supplies an external simulator. Independent evaluation histories are held separately. All observations and energy values originate from numerical simulations.
