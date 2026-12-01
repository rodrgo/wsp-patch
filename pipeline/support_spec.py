"""Helpers for reading the repair's coordinate file.

A coordinate file stores, per edited tensor `name`, the columns the repair touches
(`name.columns`), the per-entry mask (`name.mask`), the unit directions, the honest
coefficients and the base columns. These helpers read that schema; the projection
and audit live in patch_space.py and self_contained_norms.py.
"""


def tensor_names(coordinates):
    return sorted({k[:-len('.columns')] for k in coordinates if k.endswith('.columns')})


def frozen_vector(coordinates, name, mask):
    """Boolean vector over the masked entries of one tensor, or None when no column is frozen."""
    key = name + '.frozen_columns'
    if key not in coordinates:
        return None
    return coordinates[key].bool()[None, :].expand_as(mask)[mask]
