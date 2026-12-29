"""Score one held-out PTB-XL example with locally trained weights."""
import argparse
from train import records, features, waveform, signal, forward, sigmoid, np

def predict_report(text):
    x = features(text)
    if len(text.strip()) < 3 or not len(x):
        raise ValueError("Missing or too short report")
    with np.load("reports.npz",allow_pickle=False) as model:
        return float(sigmoid(model["w"][x].sum()/np.sqrt(len(x))+model["b"]))

def predict_signal(path):
    with np.load("ecg.npz",allow_pickle=False) as model:
        params = [model[f"arr_{i}"] for i in range(6)]
    return float(forward(waveform(path)[None],params)[0][0])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("index",type=int,default=0,nargs="?")
    parser.add_argument("--reports-only",action="store_true")
    args = parser.parse_args()
    path,text,label = records()[2][args.index]
    print("Dataset label",label)
    print("Report MI score",predict_report(text))
    if not args.reports_only:
        print("Waveform MI score",predict_signal(signal(path)))

