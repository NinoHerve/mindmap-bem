"""
Module Name: bem.py
Description: Build nested 3-layer BEM surfaces from a head segmentation.

Layers are fitted from the inside out: the inner skull is pushed away from the
brain (optional), the outer skull away from the inner skull, and the skin away
from the outer skull. Each layer is kept outside both the previous layer's mask
and its fitted surface, so it encloses the previous one even where that one
stopped short of, or went past, its mask. ``build_bem`` still checks the
layers (``check_bem``) and refuses to write ones that aren't closed and nested.

By default both skull surfaces close just below the brain (``close_skull_base``):
the face, jaw and neck count as scalp, not bone. See ``docs/decisions.md``.

Author: Nino Herve
License: MIT
"""

import warnings
from pathlib import Path

import numpy as np
import nibabel as nib
import pyvista as pv

from mindmap_bem.fitting import fit_surface_to_mask, surface_to_mask, to_ras
from mindmap_bem.io import check_bem_files, make_volume_info, polydata_transform, ras_to_tkras, write_bem_surfaces
from mindmap_bem.labels import read_bem_labels, read_skull_base
from mindmap_bem.masks import close_mask, labels_to_mask, near_mask, prepare_mask, signed_distance_interpolator
from mindmap_bem.quality import _bem_report

# mm above the bottom of the field of view removed below each layer
# (caps surfaces above the neck)
DEFAULT_Z_FLOORS = {"inner_skull": 45.0, "outer_skull": 35.0, "skin": 20.0}


def build_bem_layers(
    seg: nib.spatialimages.SpatialImage,
    labels: str | Path | dict = "charm",
    brain_mask: nib.spatialimages.SpatialImage | None = None,
    closing_radius: float = 10.0,
    z_floors: dict[str, float | None] | None = None,
    n_smooth: int = 10,
    close_skull_base: bool = True,
    skull_thickness: float = 10.0,
    vessel_reach: float = 3.0,
    **kwargs,
) -> dict[str, pv.PolyData]:
    """
    Build BEM layers from a segmentation.

    Parameters
    ----------
    seg: nibabel image
        Integer label volume (e.g. CHARM's ``segmentation/labeling.nii.gz``),
        any orientation and voxel size.

    labels: str | Path | dict
        Label preset name, YAML config path, parsed config, or an already
        resolved ``{layer: [ids]}`` dict. See ``mindmap_bem.labels``.

    brain_mask: nibabel image | None
        Brain mask on the same voxel grid as ``seg``. If given, the inner skull
        is kept at least ``inner_gap`` mm outside of it.

    closing_radius: float
        Radius (mm) of the morphological closing applied to each mask.

    z_floors: dict | None
        Per-layer floor (mm above the bottom of the field of view), see
        ``DEFAULT_Z_FLOORS``. Set a layer to None to disable. With
        ``close_skull_base`` the outer skull has no floor unless given here.

    n_smooth: int
        Laplacian smoothing iterations per fitting step.

    close_skull_base: bool
        Close both skull surfaces just below the brain, so that the face, jaw
        and neck count as scalp rather than bone (default). Below the skull
        base the head is mostly soft tissue, and treating it as bone blocks
        the currents of the basal sources (see ``docs/decisions.md``). False
        keeps all the bone of the segmentation in the outer skull, down to
        the z floors.

        The outer skull keeps only the bone within ``skull_thickness`` mm of
        the inner skull. The label config's optional ``skull_base`` section
        (see ``mindmap_bem.labels``, set in the ``charm`` preset) also keeps
        the inner skull off the neck vessels and cuts it at the foramen
        magnum; without it, only the bone is restricted.

    skull_thickness: float
        With ``close_skull_base``: bone farther than this (mm) from the inner
        skull is left out of the outer skull.

    vessel_reach: float
        With ``close_skull_base``: vessel voxels farther than this (mm) from
        the rest of the inner skull are left out of it.

    kwargs: dict
        Passed to ``fit_surface_to_volume`` (iterations, step_size, ...).

    Returns
    -------
    layers: dict[str, pv.PolyData]
        ``inner_skull``, ``outer_skull`` and ``skin`` surfaces in scanner RAS (mm).
    """
    skull_base = read_skull_base(labels)
    if not (isinstance(labels, dict) and "layers" not in labels):
        labels = read_bem_labels(labels)

    no_outer_floor = {"outer_skull": None} if close_skull_base else {}
    z_floors = {**DEFAULT_Z_FLOORS, **no_outer_floor, **(z_floors or {})}

    # fit on a RAS grid so that the z floors act along inferior -> superior
    seg = to_ras(seg)
    seg_data = np.asanyarray(seg.dataobj)
    zooms = tuple(float(z) for z in seg.header.get_zooms()[:3])

    def to_img(mask):
        return nib.Nifti1Image(mask.astype(np.uint8), seg.affine)

    def layer_mask(layer):
        return to_img(close_mask(labels_to_mask(seg_data, labels[layer]), closing_radius, zooms))

    if close_skull_base:
        inner, outer = _skull_base_masks(
            seg_data, labels, skull_base, zooms, closing_radius, skull_thickness, vessel_reach,
        )
        skull_masks = {"inner_skull": to_img(inner), "outer_skull": to_img(outer)}
    else:
        skull_masks = {layer: layer_mask(layer) for layer in ("inner_skull", "outer_skull")}

    # brain constraint (only its distance field is needed)
    brain_interp = None
    if brain_mask is not None:
        brain_mask = to_ras(brain_mask)
        _check_same_grid(seg, brain_mask)
        brain = close_mask(np.asanyarray(brain_mask.dataobj) > 0.5, closing_radius, zooms)
        brain_interp = signed_distance_interpolator(prepare_mask(brain, zooms=zooms), zooms)

    def enclosed(mesh, interp):
        """What the next layer must stay outside of: this layer's mask and its fitted surface."""
        surface = signed_distance_interpolator(surface_to_mask(mesh, seg), zooms)
        return _union(interp, surface)

    # inner skull
    iskull_mesh, iskull_interp = fit_surface_to_mask(
        skull_masks["inner_skull"], inner_interpolator=brain_interp,
        z_floor=z_floors["inner_skull"], n_smooth=n_smooth, **kwargs,
    )

    # outer skull
    oskull_mesh, oskull_interp = fit_surface_to_mask(
        skull_masks["outer_skull"], inner_interpolator=enclosed(iskull_mesh, iskull_interp),
        z_floor=z_floors["outer_skull"], n_smooth=n_smooth, **kwargs,
    )

    # skin
    skin_mesh, _ = fit_surface_to_mask(
        layer_mask("skin"), inner_interpolator=enclosed(oskull_mesh, oskull_interp),
        z_floor=z_floors["skin"], n_smooth=n_smooth, **kwargs,
    )

    return {
        "inner_skull": iskull_mesh,
        "outer_skull": oskull_mesh,
        "skin": skin_mesh,
    }


def _skull_base_masks(seg_data, labels, skull_base, zooms, closing_radius, thickness, reach):
    """
    Inner- and outer-skull masks closed just below the brain (RAS grid).

    - inner: the inner-skull labels without the vessels, plus the vessel
      voxels within ``reach`` mm of them, cut below the lowest voxel of the
      foramen-magnum labels;
    - outer: the inner mask plus the bone (outer-skull labels that aren't
      inner-skull labels) within ``thickness`` mm of it.
    """
    vessels = set(skull_base["vessels"])
    core = labels_to_mask(seg_data, [i for i in labels["inner_skull"] if i not in vessels])
    if not core.any():
        raise ValueError("The inner skull is empty without its vessel labels (check the label config).")

    # foramen magnum: everything below the lowest voxel of these labels is left out
    cut = 0
    if skull_base["foramen_magnum"]:
        levels = np.nonzero(labels_to_mask(seg_data, skull_base["foramen_magnum"]).any(axis=(0, 1)))[0]
        cut = int(levels[0]) if len(levels) else 0
    core[:, :, :cut] = False

    inner = core
    if vessels:
        inner = core | near_mask(labels_to_mask(seg_data, sorted(vessels)), core, reach, zooms)
    inner = close_mask(inner, closing_radius, zooms)
    inner[:, :, :cut] = False

    bone_ids = sorted(set(labels["outer_skull"]) - set(labels["inner_skull"]))
    outer = inner | near_mask(labels_to_mask(seg_data, bone_ids), inner, thickness, zooms)
    outer = close_mask(outer, closing_radius, zooms)

    return inner, outer


def _union(*fields):
    """
    Signed distance (positive inside) of the union of several volumes: the
    largest of their distances. Same call signature as each field.
    """
    def field(points):
        return np.max([f(points) for f in fields], axis=0)
    return field


def transform_layers(layers: dict[str, pv.PolyData], trans: np.ndarray) -> dict[str, pv.PolyData]:
    """Apply a 4x4 transform to every BEM layer (in place)."""
    for k in layers:
        layers[k] = polydata_transform(layers[k], trans)

    return layers


def build_bem(
    seg: str | Path | nib.spatialimages.SpatialImage,
    out_dir: str | Path,
    labels: str | Path | dict = "charm",
    brain_mask: str | Path | nib.spatialimages.SpatialImage | None = None,
    fs_t1: str | Path | None = None,
    overwrite: bool = False,
    check: bool = True,
    **kwargs,
) -> dict[str, pv.PolyData]:
    """
    Segmentation in, MNE-readable surfaces out.

    Fits the layers and writes ``inner_skull.surf``, ``outer_skull.surf`` and
    ``outer_skin.surf`` to ``out_dir`` (for MNE: ``$SUBJECTS_DIR/<subject>/bem``).

    Parameters
    ----------
    seg: path or nibabel image
        Integer label volume.

    out_dir: path
        Output folder.

    fs_t1: path | None
        Coordinate frame of the output surfaces:

        - None (default): scanner RAS of the segmentation. No FreeSurfer
          needed; compute your head -> MRI ``trans`` against these surfaces.
        - path to a FreeSurfer recon's ``mri/T1.mgz`` (same subject, same
          scanner space): that recon's tkRAS, i.e. MNE's "MRI" frame when the
          source space comes from FreeSurfer.

    check: bool
        Run ``check_bem`` on the fitted layers and raise a ``ValueError``
        instead of writing them if a surface is folded or the layers aren't
        nested by at least 1 mm. False writes them anyway (with a warning),
        e.g. to inspect a failed fit.

    labels, brain_mask, kwargs:
        See ``build_bem_layers``.

    Returns
    -------
    layers: dict[str, pv.PolyData]
        Layers in the output frame (mm).
    """
    # fail now rather than after the fit
    check_bem_files(out_dir, overwrite)

    seg = nib.load(seg) if isinstance(seg, (str, Path)) else seg
    if isinstance(brain_mask, (str, Path)):
        brain_mask = nib.load(brain_mask)

    layers = build_bem_layers(seg, labels, brain_mask=brain_mask, **kwargs)

    ok, report = _bem_report(layers)
    if not ok:
        report = "\n".join(report)
        if check:
            raise ValueError(
                f"The fitted BEM layers failed check_bem, nothing was written to {out_dir}:\n{report}\n"
                "Pass check=False (--no-check) to write them anyway for inspection."
            )
        warnings.warn(f"Writing BEM layers that fail check_bem:\n{report}", stacklevel=2)

    volume_info = None
    if fs_t1 is not None:
        trans = ras_to_tkras(fs_t1)
        if np.linalg.det(trans[:3, :3]) < 0:
            warnings.warn(
                f"{fs_t1} is not in FreeSurfer's LIA voxel order, so its tkRAS is a mirror of "
                "scanner RAS. The surfaces are valid but MNE cannot decimate them "
                "(use ico=None in mne.make_bem_model). Create the file with setup_mne_subject instead.",
                stacklevel=2,
            )
        layers = transform_layers(layers, trans)
        volume_info = make_volume_info(fs_t1)

    write_bem_surfaces(out_dir, layers, volume_info, overwrite=overwrite)

    return layers


def _check_same_grid(a, b):
    if a.shape[:3] != b.shape[:3] or not np.allclose(a.affine, b.affine, atol=1e-3):
        raise ValueError(
            "brain_mask must be on the same voxel grid as the segmentation "
            f"(shapes {a.shape[:3]} vs {b.shape[:3]}); resample it first."
        )
