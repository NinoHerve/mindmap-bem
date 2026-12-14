# Changelog

## 0.2.0 (unreleased)

- **Changed default output:** the skull is closed just below the brain
  (`close_skull_base=True`). The outer skull keeps only the bone within
  `skull_thickness` (10 mm) of the inner skull, and the inner skull stops at the
  foramen magnum instead of following the neck vessels. The face, jaw and neck now
  belong to the scalp compartment. On ds000117 this halved the EEG sources
  mislocalised against FLASH (see `docs/decisions.md`). Pass
  `close_skull_base=False` (`--no-close-skull-base`) for the 0.1.0 surfaces.
- **Changed default:** `n_smooth` 10 instead of 20. The surfaces lie a median
  0.4 mm inside their masks instead of 0.7 mm. On ds000117 (16 subjects) every BEM
  passes `check_bem` without folds, the fold guard never acts, and MNE accepts all
  of them. Pass `n_smooth=20` (`--n-smooth 20`) for the 0.1.0 smoothing.
- New parameters `close_skull_base`, `skull_thickness`, `vessel_reach`; CLI
  `--close-skull-base/--no-close-skull-base`, `--skull-thickness`.
- Label configs take an optional `skull_base` section (vessels, foramen-magnum
  labels), read with `mb.read_skull_base`. In the `charm` preset,
  `Vascular_Internal` is split into `Vessels` and `Choroid_Plexus`; the layers'
  labels are unchanged.

## 0.1.0 (2026-11-23)

First release.

- Nested BEM surfaces (inner skull, outer skull, skin) from a T1 via SimNIBS CHARM, or
  from any segmentation with a YAML label config, written for `mne.make_bem_model`.
- The fit can't fold and gives the same result with every VTK version; layers are kept
  at least 2 mm apart (see `docs/decisions.md`).
- `build_bem` refuses to write surfaces that fail `check_bem` (`--no-check` to override).
- Forward-model comparison metrics: `common_leadfields`, `rdm`, `lnmag`.
- `run_charm` stops CHARM on Ctrl+C or `stop_charm()`, and logs to a file of your choice.
