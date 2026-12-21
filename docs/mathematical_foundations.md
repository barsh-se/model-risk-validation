# Mathematical foundations

## 1. Risk-neutral dynamics

Let spot $S$, variance $v$, interest rate $r$, dividend yield $q$, mean
reversion $\kappa$, long-run variance $\theta$, volatility of variance $\xi$ and
instantaneous correlation $\rho$ describe the market. Here $v_t$ is annualised
instantaneous variance and $\sqrt{v_t}$ is volatility. Rates are continuously
compounded and constant. Time starts at zero, maturity $T$ is measured in years,
and $K$ is the strike. The two Brownian motions are defined under the risk-neutral
measure $\mathbb{Q}$.

$$
dS_t=(r-q)S_t\,dt+\sqrt{v_t}S_t\,dW_t^S,
\qquad
dv_t=\kappa(\theta-v_t)dt+\xi\sqrt{v_t}\,dW_t^v,
$$

$$
d\langle W^S,W^v\rangle_t=\rho\,dt.
$$

European calls and puts pay respectively $(S_T-K)^+$ and $(K-S_T)^+$.
The reference call and put values are

$$
C=e^{-rT}\mathbb{E}^{\mathbb{Q}}[(S_T-K)^+],\qquad
P=e^{-rT}\mathbb{E}^{\mathbb{Q}}[(K-S_T)^+].
$$

The positive part means $x^+=\max(x,0)$. The Feller margin is
$2\kappa\theta-\xi^2$. With positive initial variance and positive long-run
variance, the condition $2\kappa\theta\ge\xi^2$ makes zero inaccessible.
A negative margin permits the variance process to reach zero and forms a
relevant stress regime. The variance process remains non-negative.

## 2. Black-Scholes-Merton and deterministic variance

For $T>0$ and $\sigma>0$, define the forward $F=S_0e^{(r-q)T}$,
total standard deviation $a=\sigma\sqrt{T}$ and
$d_1=\log(F/K)/a+a/2$, $d_2=d_1-a$,

$$
C=e^{-rT}[F\Phi(d_1)-K\Phi(d_2)].
$$

Here $\Phi$ denotes the standard normal cumulative distribution function.
Under constant volatility $\sigma$, put value follows from put-call parity.

The expected integrated variance, conditional on the initial variance, is

$$
I(T)=\mathbb{E}^{\mathbb{Q}}\left[\int_0^T v_t\,dt\mid v_0\right]=\theta T+(v_0-\theta)\frac{1-e^{-\kappa T}}{\kappa}.
$$

When $\xi=0$, the variance path is deterministic and, for $T>0$, the Heston
price equals Black-Scholes-Merton with effective volatility $\sqrt{I(T)/T}$.
This provides a limiting-case implementation test.

## 3. Heston characteristic function

Write the log-forward return as $X=\log(S_T/F)$. The transform is
$\phi_H(z)=\mathbb{E}^{\mathbb{Q}}[e^{izX}]$ for complex frequency $z$
where the expectation exists. Let $i^2=-1$. For $\xi>0$, define

$$
b=\kappa-i\rho\xi z,\quad
d=\sqrt{b^2+\xi^2(z^2+iz)},\quad
g=(b-d)/(b+d).
$$

The transform is

$$
\phi_H(z)=\exp\left[
\frac{\kappa\theta}{\xi^2}
\left((b-d)T-2\log\frac{1-ge^{-dT}}{1-g}\right)
+\frac{v_0(b-d)}{\xi^2}\frac{1-e^{-dT}}{1-ge^{-dT}}
\right].
$$

The implementation uses the principal square root, rationalises $(b-d)$, and uses
complex `log1p` and `expm1` to reduce cancellation. The transform satisfies
$\phi_H(0)=\phi_H(-i)=1$. The latter follows from the normalised
risk-neutral forward expectation.

## 4. Lewis inversion and numerical accuracy

Let $\phi_B$ be the Black-Scholes log-forward characteristic function with total
variance $I(T)$, with $\phi_B(z)=\exp[-I(T)(z^2+iz)/2]$.
Let $C_B$ denote its analytical call price. Subtract its transform inside the
pricing integral to obtain

$$
C_H=C_B+\frac{e^{-rT}\sqrt{FK}}{\pi}
\int_0^\infty
\frac{\operatorname{Re}[e^{iu\log(F/K)}
(\phi_B(u-i/2)-\phi_H(u-i/2))]}{u^2+1/4}\,du.
$$

This control variate improves numerical accuracy, particularly when stochastic
volatility is close to deterministic variance. The same correction applies to
puts by put-call parity. The fixed Gauss-Legendre rule uses 512 nodes and a
finite cutoff of 500. A refined rule and adaptive quadrature to infinity
check truncation and discretisation errors. A finite cutoff may require
refinement for short expiries or extreme parameter combinations.

An initial quadrature check uses 128 Latin hypercube draws (seed 2026) over the
configured contract and market ranges, with spot fixed at 100. The 512-node
and 1024-node rules differed by a median of approximately 2.87e-13 and a maximum
of 7.08e-12 currency units in the local experiment. The adaptive result on the
contract with the largest difference agreed with both rules to within 1e-10.
The test suite repeats the fixed-rule comparison using a tolerance of 2e-5.
Both rules evaluate the same characteristic function, so the comparison
isolates numerical integration error.

The valuation implementation leaves quadrature errors visible instead of
clipping prices to financial bounds. The numerical benchmarks use independent
Monte Carlo simulation and QuantLib to assess the transform implementation.

## 5. Financial restrictions

For a call,

$$
\max(S_0 e^{-qT}-K e^{-rT},0)\le C\le S_0e^{-qT}.
$$

For a put and a matched call-put pair,

$$
\max(Ke^{-rT}-S_0e^{-qT},0)\le P\le Ke^{-rT},\qquad
C-P=S_0e^{-qT}-Ke^{-rT}.
$$

Both prices are homogeneous of degree one in spot and strike, meaning
$V(\lambda S,\lambda K)=\lambda V(S,K)$ for $\lambda>0$ with other inputs fixed.
Call value is non-decreasing in spot and non-increasing and convex in strike.
Put value is non-increasing in spot and non-decreasing and convex in strike.
At expiration both prices equal their respective intrinsic payoffs. These
properties provide reference checks and candidate model risk diagnostics.

## References

- [Heston (1993)](https://doi.org/10.1093/rfs/6.2.327), stochastic volatility pricing.
- [Mrázek and Pospíšil (2017)](https://doi.org/10.1515/math-2017-0058), characteristic function pricing and simulation methods.
- [Albrecher et al. (2007)](https://tugraz.elsevierpure.com/en/publications/the-little-heston-trap/), numerical stability of the Heston transform.
