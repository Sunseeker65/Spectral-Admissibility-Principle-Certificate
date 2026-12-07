# The Spectral Admissibility Principle (SAP)

*Spectral Geometry as a Determinant of Quantum State Admissibility*

ESGSG — Elliptic Spectral Geometry of Semiclassical Gravity

## S001 — first verification candidate

Lean / Mathlib v4.36.0. Upload the entire repository tree, including the hidden `.github/workflows` directory. The supplied GLT module (`Lemniscatic.lean`) is copied byte-for-byte from the author's uploaded baseline. No FHT dependency is introduced.

New module `SAP.lean`: 27 named theorem declarations and 27 explicit dependency reports. The GLT contributes 405 previous declarations. The CI requires 432 distinct reports in total, only standard Lean axioms, both independent module checks successful, and a warning-failing Lake build. Counts describe declarations, not the extent of the physics proven.

The central new candidate `SAP.glt_flat_admissible_iff` connects actual GLT Cauchy solutions to positive invariant quadratic forms at every reference phase, with the threshold `lam*b.M < T` for flat nonnegative spectral energies. It uses the actual gap and edge growth theorems and an upper-band conserved form. The form is a precision form, not itself the quantum covariance. This is a one-mode result on rescaled reference dynamics; no global quantum field, CCR representation, Hadamard condition or physical metric continuation has been certified.

## Run

```sh
lake update
lake build --wfail
lake env lean Lemniscatic.lean
lake env lean SAP.lean
```

GitHub Actions performs both source-level checks and strict dependency coverage automatically. Commit the generated `lake-manifest.json` after a successful first run to retain the resolved dependency revisions. Share the complete `sap-S001-*.log` artifact for the next correction/extension round.

## Status

The new proofs have not been compiled locally: no Lean executable is available in the authoring environment. Static source counts and original GLT byte equality checked. The upstream toolchain is the same as the supplied GLT baseline. S001 is a candidate, not a successful run. See `S001_REGISTER.md` for scope and outstanding tasks.
