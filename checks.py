"""Finite differences for CNN, recurrent weights and readout."""
import numpy as np
from train import forward, gradients, features

rng = np.random.default_rng(3)
x = rng.normal(size=(3,1000,12))
y = np.array([1,0,1])
params = [rng.normal(size=s)*.1 for s in [(120,4),(4,3),(3,3),(3,),(3,),(1,)]]
def loss():
    p = forward(x,params)[0]
    return -np.mean(y*np.log(p)+(1-y)*np.log1p(-p))

for param,grad in zip(params,gradients(x,y,params)):
    direction = rng.normal(size=param.shape)
    delta = 1e-6*direction
    param += delta
    high = loss()
    param -= 2*delta
    low = loss()
    param += delta
    np.testing.assert_allclose((high-low)/2e-6,(grad*direction).sum(),atol=1e-6)
np.testing.assert_array_equal(features("ABC  def"),features("abc def"))
print("Gradient and report normalization checks passed.")

