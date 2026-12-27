# Quasinormal modes, greybody factors and Hawking radiation of a regular hedgehog black hole

Numerical code accompanying the article

> **Quasinormal modes, greybody factors and Hawking radiation of a regular hedgehog black hole**

The notebook **`hedgehog_black_hole.ipynb`** computes the results and shows the four figures and the tables of the article. It is a single self-contained file. The same calculation can be run from the command line with `run_all.py`.

The background is the regular black hole of S. Bahamonde, Phys. Rev. D 114, 024016 (2026), [arXiv:2604.15758](https://arxiv.org/abs/2604.15758):

    f(r) = 1 - 2m(r)/r,   m(r) = (2M/pi) [arctan x + x(x^2-1)/(1+x^2)^2],   x = r/L.

The fields are massless scalar, Dirac and electromagnetic test fields. Units are G = c = hbar = k_B = 1 and M = 1.

## Run

Python 3.10 or newer. Worker processes are started with the "spawn" method, the one available on Windows, macOS and Linux.

### Jupyter

```bash
pip install -r requirements.txt
jupyter notebook hedgehog_black_hole.ipynb      # then "Run All"
```

The first cell installs missing packages. The number of cores is set by `WORKERS` in the first cells. The notebook writes its function definitions to the folder `hedgehog/`, because worker processes can only use functions stored in files.

### Command line

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS, Linux
pip install -r requirements.txt
python run_all.py
```

| Command | Meaning |
|---|---|
| `python run_all.py` | all CPU cores |
| `python run_all.py --workers 4` | four processes |
| `python run_all.py --workers 1` | no parallel processes |
| `python run_all.py --out my_results` | another output folder |

The run takes about 20 seconds on four cores. Each of the seven stages has a progress bar that advances as soon as any core finishes a task. The results do not depend on the number of processes.

## Output

| File | Content |
|---|---|
| `results/tables.txt` | Tables 1-4 and the other numbers quoted in the text (command line only) |
| `results/results.json` | all computed data |
| `results/figures/*.pdf`, `*.png` | the four figures |
| `results/figures/*.tex` | the same figures as pgfplots code, as used in the manuscript (command line only) |

The folder `results/` in this repository contains a finished run. A new run overwrites it.

## Where each result comes from

| Article | Module |
|---|---|
| Sec. 2 and Fig. 1, background and temperature | `hedgehog/model.py`, `hedgehog/hawking.py` |
| Table 1, Fig. 2, Eq. (14), quasinormal modes by two methods | `hedgehog/qnm.py` |
| Fig. 3 and Eq. (15), greybody factors | `hedgehog/greybody.py` |
| Table 2, Volterra series about Schwarzschild | `hedgehog/volterra.py` |
| Table 3, Table 4, Fig. 4, Hawking emission, near-extremal scaling, evaporation | `hedgehog/hawking.py` |
| Drawing of all figures | `hedgehog/figures.py` |
| Tables 1-4 and other numbers as text | `hedgehog/tables.py` |
| Order of the stages, parallel execution | `hedgehog/compute.py`, `hedgehog/parallel.py` |

## Citation

If you use this code, please cite the article (reference will be added after publication).

## License

MIT, see [LICENSE](LICENSE).
