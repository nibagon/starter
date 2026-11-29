"""Allow a missing requested nut to compete on silhouette despite a confident wrong pixel label."""
from time import perf_counter
from . import official_perception as op
from .official_parts import component_lists,fit_anchor


def install(vision):
    original=vision._nut_alternatives
    def alternatives(masks,cameras,fixture,catalogue,deadline=float("inf")):
        choices=original(masks,cameras,fixture,catalogue,deadline)
        lists=component_lists(masks,cameras,fixture)
        for j in (2,1,0):
            for item in lists[j]:
                if perf_counter()>=deadline:return choices
                if item["vote"][1]>.035 or item["area"]<15 or item["span"]>=100:continue
                p=fit_anchor(j,item,"nut",lists,cameras,catalogue.bank["nut"],fixture.table)
                if p and p["overlap"]>.60 and p["score"]>.27 and p["views"]>=2:
                    choices.append(p)
        return sorted(choices,key=lambda p:-p["score"])
    vision._nut_alternatives=alternatives
