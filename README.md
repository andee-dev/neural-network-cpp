# Matrix

Build the Matrix library and its dependency-free unit tests with CMake 3.20 or newer and a compiler supporting C++23 mode:

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

For a library-only build, configure with `-DBUILD_TESTING=OFF`.

Arithmetic tests cover matrices and vectors represented as `N x 1` column
matrices or `1 x N` row matrices, including dot products, outer products,
matrix-vector multiplication and invalid dimensions.

`FeedForwardNetwork::forward` returns `void`. Its public-interface tests check that valid
`N x 1` column inputs are accepted for single-layer, expanding, contracting,
and deep networks, successive calls complete, and input values are preserved.
They also exercise reuse after an earlier input is modified and destroyed, and
require `std::invalid_argument` for incompatible input shapes. Each case runs
in a separate process so a crash does not hide other failures.
Activations are private and there is no output accessor, so these tests cannot
verify output dimensions, sigmoid values, numerical repeatability, or cached
activation ownership. Those checks need a public way to observe activations.
Run them with `ctest --test-dir build -R '^forward_' --output-on-failure`.

`FeedForwardNetwork::outputLayerError(target)` now stores output deltas after `forward`; it does not
return a matrix. Tests create fixed activations using zero weights and logit
biases, then check precalculated deltas via the resulting bias updates.
The equation is quadratic-cost sigmoid error `(a-y) * a * (1-a)`.
Tests cover mixed signs, saturation, fractional targets, repeatability, target
preservation, and invalid target shapes. A forward pass is required by the
calling convention; these tests do not require runtime enforcement.
Run with `ctest --test-dir build -R '^error_' --output-on-failure`.

`FeedForwardNetwork::backward(layer)` consumes stored deltas. Tests run `forward`,
`outputLayerError(target)`, and any necessary `hiddenLayerError` calls before updating a layer.
They cover hidden/output layers, expanding/contracting networks, unchanged
parameters with zero deltas or zero rate, successive passes, and invalid indices.
Old tests passing incompatible delta matrices were removed because the public
method no longer accepts a delta argument.
Run with `ctest --test-dir build -R '^backward_' --output-on-failure`.

`FeedForwardNetwork::train` tests use the public API to check learning toward both 0 and 1
on a single-sample sigmoid problem, unchanged predictions for zero epochs or
zero learning rate, preserved training data, and equivalent continued training
across split epoch counts (one sample, so ordering does not affect the result).
Learning tests use 400 epochs at rate 1 and require absolute prediction error
below 0.1; this is a behavioral expectation, not a general convergence guarantee.
Empty datasets, unequal sample counts, negative epochs, and incompatible input
or target shapes must throw `std::invalid_argument`. Zero epochs on valid data
is a no-op. Tests include an invalid sample beyond the first dataset entry.
Prediction-based checks require a working `predict` method. No implementation
changes are made to accommodate these tests.
Run with `ctest --test-dir build -R '^train_' --output-on-failure`.

`FeedForwardNetwork::hiddenLayerError(layer)` propagates stored errors from neuron layer + 1
into the requested hidden neuron layer (input = 0, first hidden = 1).
Tests seed output deltas via constructed targets and observe hidden deltas
through bias updates on an independent network copy. They check shapes, zero
propagation, linearity, repeated calls, and invalid indices. Direct delta-shape
and returned-result tests no longer apply to this void, stateful API.
The observation helper uses `db = -rate * delta`, so error tests also depend on
backward; fixed numerical parameter-update tests provide complementary coverage.
Run with `ctest --test-dir build -R '^layer_errors_' --output-on-failure`.

`FeedForwardNetwork::sigmoidDerivative(a)` takes sigmoid activations, not pre-activation
values, and returns the elementwise derivative `a * (1 - a)` with the same
matrix shape. Tests cover hand-calculated values, endpoints, the maximum at
0.5, near-saturation values, row and column vectors, rectangular matrices,
input preservation, independent result storage, and repeated calls without
`forward`. A central finite difference of sigmoid provides a numerical check.
Run with `ctest --test-dir build -R '^sigmoid_derivative_' --output-on-failure`.

Deterministic numerical tests in `tests/network_math_tests.cpp` use the new
parameter setters/getters and fixed expected constants, independent of FeedForwardNetwork's
calculations. They assume sigmoid activation, cost `0.5 * sum((a-y)^2)`, and
SGD updates `W -= rate * delta * previousActivation^T`, `b -= rate * delta`.
All deltas must be computed using the parameters from the original forward pass.

The main fixture has topology `{2, 2, 2}`, rate `0.2`, input `(0.5, -0.25)`,
target `(1, 0)`, zero biases, hidden weights `[[0.2, 0.4], [0.6, 1.2]]`,
and output weights `[[0.4, -0.4], [-0.6, 0.6]]`. Both layers activate to
`(0.5, 0.5)`, initial cost is `0.25`, output delta is `(-0.125, 0.125)`,
and hidden delta is `(-0.03125, 0.03125)`. Tests assert every updated parameter,
then prediction `(0.5097839049133281, 0.4900110982922286)` and cost
`0.2402113481657905` after one full SGD step. Separate nonzero-bias cases
check that each bias is added exactly once, including multiple input features.
Zero-rate and zero-epoch cases check unchanged parameters directly.

The numerical hidden-error test and the `layer_errors_` tests both use
`hiddenLayerError(1)` for hidden neuron layer 1, using `weights_[1]` and
`activations_[1]`. Stored deltas are observed through bias updates on copies.
Run the deterministic tests with
`ctest --test-dir build -R '^math_' --output-on-failure`.
