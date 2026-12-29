"""PTB-XL research baseline. Run from the project directory with Python 3.12."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from dataset import records, signal
import hashlib, json, sys

rng = np.random.default_rng(42)

def score(y, p):
    pred = p >= .5
    pos = y == 1
    neg = ~pos
    assert pos.any() and neg.any()
    wins = p[pos,None] - p[neg]
    return dict(n=len(y), mi=int(pos.sum()),
                auc=float((wins > 0).mean() + .5*(wins == 0).mean()),
                sensitivity=float(pred[pos].mean()), specificity=float((~pred[neg]).mean()))

def sigmoid(x):
    return 1 / (1 + np.exp(-x.clip(-30,30)))

def features(report):
    # Stable hashing avoids a vocabulary fitted on held-out reports.
    text = " " + " ".join(report.casefold().split()) + " "
    indices = [int.from_bytes(hashlib.blake2s(text[i:i+n].encode(), digest_size=2).digest(),"little")
               for n in (3,4,5) for i in range(len(text)-n+1)]
    return np.unique(indices)

def reports(groups):
    data = []
    for group in groups:
        pairs = [(features(t),y) for _,t,y in group if len(t.strip()) >= 3]
        data.append(([x for x,_ in pairs],np.array([y for _,y in pairs])))
    w = np.zeros(65536)
    b = 0.
    X,Y = data[0]
    best = -1
    for epoch in range(6):
        for i in rng.permutation(len(Y)):
            x = X[i]
            scale = np.sqrt(len(x))
            delta = .35 / np.sqrt(epoch+1) * (Y[i]-sigmoid(w[x].sum()/scale+b))
            w[x] += delta/scale
            b += .1*delta
        def predict(xs):
            return sigmoid(np.array([w[x].sum()/np.sqrt(len(x))+b for x in xs]))
        valid = score(data[1][1],predict(data[1][0]))
        if valid["auc"] > best:
            best, saved = valid["auc"], (w.copy(),b)
    w,b = saved
    np.savez("reports.npz",w=w,b=b)
    return dict(train=len(Y),validation_auc=best,test=score(data[2][1],predict(data[2][0])))

def waveform(path):
    # PTB-XL records100, interleaved little-endian signed 16-bit samples.
    x = np.fromfile(path,dtype="<i2").reshape(1000,12).astype(float)
    x -= x.mean(0)
    return x / max(x.std(),1.)

def forward(x, params):
    K,A,R,b,V,c = params
    # Shared 10-sample convolution at stride 5, then average pooling.
    windows = np.lib.stride_tricks.sliding_window_view(x,10,axis=1)[:,:980:5]
    windows = windows.reshape(len(x),49,4,120)
    act = np.maximum(windows @ K,0)
    z = act.mean(2)
    h = [np.zeros((len(x),R.shape[0]))]
    for step in z.transpose(1,0,2):
        h.append(np.tanh(step @ A + h[-1] @ R + b))
    pooled = np.mean(h[1:],0)
    return sigmoid(pooled @ V + c), (windows,act,z,h,pooled)

def gradients(x,y,params):
    K,A,R,b,V,c = params
    p,(windows,act,z,h,pooled) = forward(x,params)
    err = (p-y)/len(y)
    d = err[:,None]*V/49
    carry = 0
    dz = np.empty_like(z)
    dA,dR,db = [np.zeros_like(a) for a in (A,R,b)]
    for i in reversed(range(49)):
        g = (d+carry)*(1-h[i+1]**2)
        dA += z[:,i].T @ g
        dR += h[i].T @ g
        db += g.sum(0)
        dz[:,i] = g @ A.T
        carry = g @ R.T
    dK = windows.reshape(-1,120).T @ ((act>0)*dz[:,:,None,:]/4).reshape(-1,K.shape[1])
    return [dK,dA,dR,db,pooled.T @ err,np.array([err.sum()])]

def ecg(groups,limits):
    data = []
    for group,n in zip(groups,limits):
        rows = group[:n]
        data.append((np.stack([waveform(signal(path)) for path,_,_ in rows]),
                     np.array([y for _,_,y in rows])))
    X,Y = data[0]
    def init(n,m):
        return rng.normal(size=(n,m))/np.sqrt(n)
    params = [init(120,24),init(24,16),init(16,16)*.6,np.zeros(16),init(16,1).ravel(),np.zeros(1)]
    m,v = [np.zeros_like(a) for a in params],[np.zeros_like(a) for a in params]
    best,step = -1,0
    def evaluate(pair):
        x,y = pair
        p = np.concatenate([forward(x[i:i+32],params)[0] for i in range(0,len(x),32)])
        return score(y,p)
    for epoch in range(20):
        order = rng.permutation(len(Y))
        for i in range(0,len(Y),32):
            ix = order[i:i+32]
            step += 1
            for j,g in enumerate(gradients(X[ix],Y[ix],params)):
                m[j] = .9*m[j]+.1*g
                v[j] = .999*v[j]+.001*g*g
                params[j] -= .003*m[j]/(1-.9**step)/(np.sqrt(v[j]/(1-.999**step))+1e-8)
        auc = evaluate(data[1])["auc"]
        if auc > best:
            best,saved = auc,[a.copy() for a in params]
    params = saved
    np.savez("ecg.npz",*params)
    return dict(train=len(Y),validation_auc=best,test=evaluate(data[2]))

if __name__ == "__main__":
    groups = records()
    if "reports" in sys.argv:
        result = reports(groups)
    else:
        result = ecg(groups,[None]*3 if "--full" in sys.argv else [256,64,64])
    print(json.dumps(result,indent=2))

