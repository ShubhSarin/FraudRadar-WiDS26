import numpy as np

for name in ["wikipedia", "reddit", "mooc"]:
    path = f"{name}.npz"

    with np.load(path) as data:
        print(f"\n{name.upper()}")
        print("Keys:", data.files)

        for key in ["src", "dst", "t", "msg", "y"]:
            arr = data[key]
            print(f"{key:5} shape={arr.shape}, dtype={arr.dtype}")