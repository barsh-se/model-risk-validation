# Model specifications

## Pricing representation

Each estimator learns the normalised call price

$$
f(x)=C(S,K,T,r,q,v_0,\theta,\kappa,\xi,\rho)/S,
$$

where $x=(K/S,T,r,q,v_0,\theta,\kappa,\xi,\rho)$ contains relative strike,
maturity, the two rates and the five Heston variance and correlation parameters.
This representation makes homogeneity structural and removes arbitrary currency scale. The pricing
interface multiplies the prediction by spot, obtains puts from put-call parity and
uses the exact intrinsic payoff at expiration.

The baseline estimates remain unrestricted at positive maturity. Financial bound
and convexity failures can therefore be identified during validation.

## Candidate estimators

| Model | Specification |
|---|---|
| Polynomial ridge | Degree-two features, scaled inputs and regularised least squares |
| Gradient boosted trees | Histogram-based squared-error boosting with fixed tree complexity |
| Feedforward network | Three hidden layers with 64 units and smooth SiLU activations |
| Residual network | Two residual blocks at width 64 |
| Ensemble | Arithmetic mean of feedforward networks fitted with three estimation seeds |

The ridge model supplies a transparent low-complexity benchmark. Tree-based boosting
offers nonlinear split interactions and has limited derivative regularity. Smooth neural
activations permit automatic differentiation of prices, including second derivatives.
The residual architecture adds skip connections and tests whether additional capacity
improves reliability. The ensemble measures variation across fitting seeds, which
requires separate interval calibration.

All models use the same training reference prices. The neural objective is the
mean squared error of normalised prices with AdamW estimation. Training-only means
and standard deviations enter the network as fixed buffers. Each neural model retains
the parameter state that minimises development error, subject to the configured epoch
limit and patience. The ensemble includes each pre-specified seed.

## Initial development results

The demo fits 4,096 training contracts and assesses 768 development contracts.
The following errors use units of spot and reflect the saved model states.

| Candidate | Development MAE | Development RMSE |
|---|---:|---:|
| Ridge | 0.009339 | 0.012722 |
| Gradient boosted | 0.006290 | 0.008295 |
| Feedforward (seed 4101) | 0.003596 | 0.005044 |
| Ensemble | 0.003195 | 0.004577 |
| Residual | 0.002724 | 0.003845 |

The residual specification has the smallest development error in this run.
Its 17,345 parameters exceed the 9,025 parameters of the feedforward model.
All neural fits reach the 120-epoch limit. The recorded development histories
allow further analysis of the estimation process. The holdout study evaluates frozen candidates using the independent partition.

## Reproducible estimation

After generating the reference data:

```bash
python -m research.fit_models
```

The fitting command reads only the training and development CSVs and uses the candidate
configurations in `configs/model_specifications.yaml`. Its output includes development
errors, learning curves, model weights, runtime, parameter counts where applicable and
a manifest containing the data hashes, configurations and artifact checksums.
The tree estimator's complexity is specified by its tree and leaf limits. Its
parameter count is reported as unavailable because it is not comparable to dense network
weights.

Model artifacts stay in the ignored `models/` directory. Load only locally generated
artifacts that match the manifest. Calibration, holdout and confirmation data remain
reserved for their designated later experiments.
