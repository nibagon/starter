"""Recheck the size of a flat washer from the wrist at the normal pickup hover."""
import numpy as np
from .official_fixture import wrist
from .official_rim import RimImage, bgr, circle, xy_grid


# Public fastener catalogue, metres: outer diameter, bore diameter, thickness.
WASHERS = {"washer_m12": (.024, .013, .0025), "washer_m16": (.030, .017, .003),
           "washer_m20": (.037, .021, .003), "washer_m33": (.060, .034, .005)}


def observe_washer_size(image, proprio, xy_prior, table_z):
    """Identify the concentric tabletop rims; return verified dimensions and centre."""
    cam = wrist(proprio)
    if image is None or cam.base_from_optical[2, 2] > -.88:
        return None
    im = bgr(image)
    if im is None:
        return None
    field = RimImage(im)
    centre = np.asarray(xy_prior, dtype=float)
    coarse = xy_grid(centre, .0015, 5)
    fits = []
    for name, (outer, hole, thick) in WASHERS.items():
        rings = [circle(d/2, table_z+thick, 64) for d in (outer, hole)]

        def scores(positions):
            arcs = []
            for points, tangents in rings:
                edge, valid = field.scores(cam, points, tangents, positions)
                arcs.append((edge*valid).reshape(-1, 8, 8).mean(axis=2))
            # Both radii should align around most of the circumference.
            strength = np.sort(np.minimum(*arcs), axis=1)
            return strength[:, 1:7].mean(axis=1)

        coarse_scores = scores(coarse)
        fine = xy_grid(coarse[coarse_scores.argmax()], .00025, 4)
        fine_scores = scores(fine)
        i = fine_scores.argmax()
        fits.append((float(fine_scores[i]), name, fine[i]))
    fits.sort(key=lambda fit: -fit[0])
    quality, name, xy = fits[0]
    if quality < 45 or quality < 1.35*fits[1][0] or np.linalg.norm(xy-centre) > .008:
        return None
    outer, hole, thick = WASHERS[name]
    return dict(catalogue=name, outer_diameter=outer, hole=hole, thickness=thick,
                centre=np.r_[xy, table_z+thick/2])
