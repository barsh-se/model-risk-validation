# Independent numerical benchmarks

The Heston reference uses the characteristic function and Lewis inversion described
in the [mathematical foundations](mathematical_foundations.md). The benchmark compares
the fixed Gauss-Legendre pricing rule, a finer rule and adaptive integration. All three
use the same transform, so their agreement measures quadrature accuracy.

The independent simulation uses full-truncation Euler. At each step,

$$
v_n^+=\max(v_n,0),\quad
v_{n+1}=v_n+\kappa(\theta-v_n^+)\Delta t+
\xi\sqrt{v_n^+\Delta t}Z_v,
$$

$$
\log S_{n+1}=\log S_n+(r-q-v_n^+/2)\Delta t+
\sqrt{v_n^+\Delta t}(\rho Z_v+\sqrt{1-\rho^2}Z_\perp).
$$

The independent innovations $Z_v$ and $Z_\perp$ are standard normal. The
step size is $\Delta t=T/N$ for $N$ time steps. Full truncation uses the
non-negative part of variance in both drift and diffusion terms while the
Euler variance state itself can become negative. The path estimate discounts
the European payoff. Simulate pairs with opposite
normal shocks, then compute the mean and standard error from independent pair
averages. The reported 95% interval measures Monte Carlo sampling error at a
given time step. Time discretisation adds bias that the interval alone cannot
quantify.

The benchmark evaluates calls and puts separately at three market configurations,
including a negative Feller margin and positive return-volatility correlation.
It compares multiple time grids and records the reference discrepancy alongside
the sampling interval. Each time grid starts the same random stream and uses its
own increments. Observed changes across step sizes contain both sampling noise
and discretisation error. A reference outside a sampling interval is a diagnostic
requiring investigation.

## Initial benchmark results

The demo run used 32,768 antithetic paths per option and 64, 128 and 256 time steps.
The maximum absolute difference between fixed and adaptive quadrature was
approximately 2.96e-8 currency units. All 18 Monte Carlo intervals contained their
adaptive reference values, including all six estimates at 256 steps. This limited
experiment supplies evidence of numerical agreement across the selected scenarios.
The intervals across time grids and option types share simulation seeds, so their
coverage observations are dependent.

See the generated `numerical_benchmarks.csv` for the measured comparisons.

## QuantLib comparison

The optional reference extra adds a separate implementation of the analytic
Heston engine. The benchmark uses a fixed evaluation date and Actual/365
day count, rounds each maturity to the nearest calendar day and passes the
matched year fraction to the local adaptive integration. This isolates
implementation disagreement from day-count differences.

In the demo with QuantLib 1.44.1, all six call and put comparisons met the
normalised numerical tolerance. The largest price difference divided by
spot was approximately 9.67e-12. The matched contract values appear in
`results/data/quantlib_benchmarks.csv`.
