import ast, csv, random, urllib.request, pathlib, concurrent.futures
root = pathlib.Path("work")
root.mkdir(exist_ok=True)
url = "https://physionet.org/files/ptb-xl/1.0.3/"
def fetch(path, dest):
    if not dest.exists():
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url + path, timeout=35) as f:
                    data = f.read()
                if path.endswith(".dat") and len(data) != 24000:
                    raise ValueError(path)
                dest.write_bytes(data)
                break
            except Exception:
                if attempt == 2:
                    raise
    return dest

def records():
    db = fetch("ptbxl_database.csv", root/"db.csv")
    codes = fetch("scp_statements.csv", root/"codes.csv")
    with codes.open(encoding="utf-8-sig") as f:
        mapping = {list(r.values())[0]:r["diagnostic_class"] for r in csv.DictReader(f)}
    groups = [[], [], []]
    patients = {}
    with db.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            tags = {mapping.get(k) for k,v in ast.literal_eval(r["scp_codes"]).items() if v > 0} - {"", None}
            if tags != {"NORM"} and not ("MI" in tags and "NORM" not in tags):
                continue
            fold = max(0, int(r["strat_fold"])-8)
            assert patients.setdefault(r["patient_id"],fold) == fold
            groups[fold].append((r["filename_lr"],r["report"].strip(),int("MI" in tags)))
    rng = random.Random(42)
    for g in groups:
        rng.shuffle(g)
    return groups

def signal(name):
    return fetch(name+".dat",root/(name.split("/")[-1]+".dat"))

if __name__ == "__main__":
    groups = records()
    print([len(g) for g in groups],flush=True)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(signal,[r[0] for g,n in zip(groups,[256,64,64]) for r in g[:n]]))

