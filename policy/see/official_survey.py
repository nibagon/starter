"""Selective second survey of goal bolts before the first pick."""
import cv2
import numpy as np
from time import perf_counter
from .official_reinspection import HOME_Q

SURVEY_OFFSETS=((.24,0.,0.,0.,0.,0.),)


def weak_parts(packet):
    selected={g["part"] for g in packet.get("goals",())}
    return {p["id"] for p in packet.get("parts",())
            if p["id"] in selected and p["kind"]=="bolt" and p["views"]<2}


def requested(packet):
    return not packet.get("goals") or bool(weak_parts(packet))


def selected(packet):
    parts={p["id"]:p for p in packet["parts"]}
    jobs=[]
    for goal in packet["goals"]:
        actor=parts[goal["part"]]
        support=parts.get(goal.get("on"))
        key=(actor["catalogue"],goal["seat"],goal["pose"],support and support["catalogue"])
        jobs.append((key,actor,support))
    return jobs


def accept(first,second):
    if not second.get("goals") or second.get("unresolved") or second.get("budget_limited") or second.get("fixture_fit_poor",True):
        return False
    if second.get("uncertain_goals"):return False
    old,new=selected(first),selected(second)
    if not old:return all(p["views"]>=2 and (s is None or s["views"]>=2) for _,p,s in new)
    weak=weak_parts(first)
    if not weak or len(old)!=len(new):return False
    remaining=list(new)
    preserve=[]
    for key,part,support in old:
        choices=[i for i,(k,p,s) in enumerate(remaining) if k==key]
        if not choices:return False
        pose=np.array(part["T_base_part"])[:3,3]
        def offset(i):return np.linalg.norm(np.array(remaining[i][1]["T_base_part"])[:3,3]-pose)
        i=min(choices,key=offset)
        distance=offset(i)
        _,q,s=remaining.pop(i)
        if part["id"] in weak:
            if q["views"]<2 or distance>.11:return False
        elif distance>.004 or q["views"]<part["views"]:return False
        else:preserve.append((q,part))
        if support is not None and (s["views"]<support["views"] or np.linalg.norm(
                np.array(s["T_base_part"])[:3,3]-np.array(support["T_base_part"])[:3,3])>.004):return False
        if support is not None:preserve.append((s,support))
    for fresh,home in preserve:
        fresh.update(home|dict(id=fresh["id"],index=fresh["index"]))
    if not first.get("fixture_fit_poor",True):
        for key in ("T_base_fixture","seats","fixture_median_px","fixture_contour_px","fixture_visible_fraction","fixture_fit_poor"):
            second[key]=first[key]
    return True


def locate(vision,obs,first,budget,failed_part=None):
    context=getattr(vision,"_survey_context",None)
    if context is None or first.get("survey_id")!=context[0] or first.get("surveyed"):return None
    if not requested(first) and failed_part is None:return None
    q=np.asarray(obs.get("proprio",{}).get("joint_pos",[]),float)
    if q.shape!=(6,) or not any(np.max(np.abs(q-HOME_Q-offset))<.035 for offset in SURVEY_OFFSETS):return None
    speed=np.asarray(obs["proprio"].get("joint_vel",[]),float)
    if speed.shape==(6,) and (not np.all(np.isfinite(speed)) or np.max(np.abs(speed))>.09):return None
    sides,bolts=vision.side_cameras,vision.retry_bolt_sources
    keep=False
    deadline=perf_counter()+budget
    try:
        if context[3] is not None and first.get("goals") and first.get("T_base_fixture") is not None:
            from .official_survey_bolt import corroborated
            result=corroborated(vision,context[3],obs,first,deadline,failed_part)
            if result is not None:
                bolts={k:v for k,v in bolts.items() if k not in weak_parts(first) and k!=failed_part}
                return result
        if failed_part is not None and not requested(first):return None
        wire=dict(obs,goal=context[1],instruction=context[2])
        remaining=deadline-perf_counter()
        if remaining<=0:return None
        result=vision.observe(wire,budget_seconds=remaining)
        keep=accept(first,result)
        if not keep:return None
        result.update(survey=False,survey_id=first["survey_id"],surveyed=True)
        return result
    except (ValueError,KeyError,TypeError,IndexError,ArithmeticError,np.linalg.LinAlgError,cv2.error):
        return None
    finally:
        vision._survey_context=context
        if not keep:vision.side_cameras,vision.retry_bolt_sources=sides,bolts
