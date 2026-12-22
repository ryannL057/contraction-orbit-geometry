# Code S1

Directional Extremal Geometry of Nonlinear Contraction Orbits from One Observed Transition

Manuscript: mathematics-4594306

This archive contains the verification and reproduction scripts, dependency
list, reading guides and source inputs used by the manuscript audit.
Document S1 is supplied separately as `mathematics-4594306-supplementary-material.pdf`.
Data S1 (`mathematics-4594306-data.zip`) contains the fixed mathematical certificates,
archived numerical results, test trajectories and figure files.

## Extract the files

Extract Code S1 first. Then extract Data S1 **inside** the resulting
`mathematics-4594306-code` folder. With both ZIP files in the current directory:

```bash
unzip mathematics-4594306-code.zip
unzip mathematics-4594306-data.zip -d mathematics-4594306-code
cd mathematics-4594306-code
```

The assembled folder should contain `run_supplement.py`, `artifacts/` and
`figs/` at the same level. Data S1 has no extra enclosing folder.
`DATA_README.md` describes its contents. The original relative paths are
preserved, so the supplied Python scripts require no path changes.

## Verify the files and run the checks

Verify the assembled release with the Python standard library:

```bash
python build_supplement.py --verify-only
```

For the mathematical checks, use Python 3.12 with SymPy 1.14.0 and mpmath 1.3.0:

```bash
python run_supplement.py --theory-only
```

These checks read fixed mathematical certificates from Data S1. They require
no trained model, MNIST images or network connection.
`THEOREM_VERIFICATION.md` maps each theorem to its checks and analytic proof.

To audit the archived numerical records as well, install the versions in
`requirements_supplement.txt`, then run:

```bash
python run_supplement.py
```

This audit also runs offline. Recomputing the monDEQ experiments requires
the external checkpoint and MNIST inputs specified in `SUPPLEMENT_MANIFEST.md`.

The `.tex`, `.bib` and `.aux` files are retained as source and audit inputs.
The complete manuscript production source and its PDF build dependencies
were supplied in the manuscript submission package.
