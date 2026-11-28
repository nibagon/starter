"""Ground placement clauses in the perceived fasteners, surveyed seats and finished-scene RGB."""
import re
import cv2
import numpy as np
from .official_parts import KINDS
from .official_goal_images import visual_goal


def seat_packets(fixture,pose):
    spec=fixture.spec
    out={}
    for key,local in fixture.sites.items():
        point=fixture.world(local[None],pose)[0]
        common=dict(id=key,centre_base=point.tolist(),top_z_base=float(point[2]),axis_base=[0.,0.,1.],yaw_base=float(pose[2]))
        if key=="tray":
            tray=spec["tray"]
            packet=dict(kind="tray",floor_z_base=fixture.table+.001*tray["floor_z"],
                        tray_inner_half_xy=[.0005*np.ptp(tray["inner_x"]),.0005*np.ptp(tray["inner_y"])])
        else:
            s=next(s for s in spec["bores"]+spec["hex_pockets"] if s["id"]==key)
            packet=dict(kind="hole_vertical" if "diameter" in s else "hex_pocket",
                        floor_z_base=fixture.table+.001*s["floor_z"],chamfer=.001*s["mouth_chamfer"],
                        intended_size=key.split("_")[1])
            if "diameter" in s:packet["diameter"]=.001*s["diameter"]
            else:packet.update(across_flats=.001*s["across_flats"],flat_normal_yaw_base=float(pose[2]+np.pi/2))
        out[key]=common|packet
    return out


def clauses(sentence):
    text=sentence.lower().replace("-"," ")
    # In these constructions the bolt is the support. Put the moved object
    # first so downstream source recovery also sees the intended part kind.
    text=re.sub(r"\b(?:cap|fit|cover)\s+([^,;.]*?\bbolt\b[^,;.]*?)\s+with\s+([^,;.]*?\bwasher\b[^,;.]*?)(?=\s+(?:and|then)\b|[,;.]|$)",
                r"place \2 on \1",text)
    text=re.sub(r"\b(?:on|over|onto|around)\s+([^,;.]*?\bbolt\b[^,;.]*?),\s*(?:place|put|slide|slip|fit|set|lower)\s+([^,;.]*?\bwasher\b[^,;.]*?)(?=\s+(?:and|then)\b|[,;.]|$)",
                r"place \2 on \1",text)
    text=re.sub(r"\bhex(?:agonal)?\s+(?:seat|slot|socket|opening)\b","hex pocket",text)
    text=re.sub(r"\b(?:round|circular|cylindrical)\s+(?:seat|slot|socket|opening)\b","hole",text)
    text=re.sub(r"\b(smaller|larger|shorter|longer|smallest|largest|middle) of (?:the )?(?:two |three )?(bolts|nuts|washers)\b",
                lambda m:m[1]+" "+m[2][:-1],text)
    prefix=re.match(r"\s*(before|after)\s+([^,]+),\s*(.+)",text)
    if prefix:
        first,second=prefix.group(2,3)
        text=" then ".join((second,first) if prefix[1]=="before" else (first,second))
    elif re.search(r"\bonce\b",text):
        later,earlier=re.split(r"\bonce\b",text,maxsplit=1)
        if re.search(r"\b(?:bolt|nut|washer)s?\b",later) and re.search(r"\b(?:bolt|nut|washer)s?\b",earlier):
            text=earlier+" then "+later
    chunks=re.split(r"[.;]|\b(?:and then|then|and|afterwards|finally)\b",text)
    result=[]
    for chunk in chunks:
        if result and result[-1][0]:
            kind=result[-1][0]
            chunk=re.sub(r"\b(smallest|largest|smaller|larger|shortest|longest|middle|other|remaining) ones?\b",
                         lambda m:m[1]+" "+kind+("s" if m[0].endswith("ones") else ""),chunk)
            chunk=re.sub(r"\bthe other(?=\s+(?:in|into|on|to|over|upright|standing)\b|\s*$)","the other "+kind,chunk)
            chunk=re.sub(r"\bthe rest\b(?!\s+of)","the remaining "+kind+"s",chunk)
        found=re.search(r"\b(bolt|nut|washer)s?\b",chunk)
        if found:
            result.append([found.group(1),chunk.strip()])
        elif re.search(r"\b(?:part|object|piece|fastener|remainder)s?\b",chunk):
            result.append([None,chunk.strip()])
        elif result and chunk.strip(" ,"):
            result[-1][1]+=" "+chunk.strip()
    if len(result)>1:
        # A common destination can follow a coordinated noun phrase.
        for i in range(len(result)-1):
            if not re.match(r"(?:the|a|an|both|each|every|all|two|three|smaller|larger|bolt|nut|washer)\b",result[i+1][1]):
                continue
            if not re.search(r"tray|pocket|hole|bore|shank|(?:over|on|onto|around)\s+(?:the\s+)?(?:\w+\s+){0,3}bolt\b",result[i][1]):
                rest=re.search(r"\b(?:in|into|to|on)\b.*",result[i+1][1])
                if rest:result[i][1]+=" "+rest.group()
    return result


def disappeared(part,cam,current,goal):
    uv=np.rint(cam.pixels(part["pos"][None])[0]).astype(int)
    x,y=uv
    radius=12
    if not (0<=x<640 and 0<=y<360):return None
    sl=np.s_[max(0,y-radius):min(360,y+radius+1),max(0,x-radius):min(640,x+radius+1)]
    visible=current[sl]>0
    if visible.sum()<7:return None
    remaining=cv2.dilate(np.uint8(goal[sl]>0),np.ones((3,3),np.uint8))
    return float(np.mean(remaining[visible]==0))


def goal_evidence(part,seat,goal_masks,goal_cameras):
    xyz=np.asarray(seat["centre_base"]).copy()
    spec=part["dimensions"]
    radius=.5*spec.get("across_flats",spec.get("outer_diameter",.025))
    if seat["kind"]=="hex_pocket":
        xyz[2]=seat["floor_z_base"]+.5*spec.get("thickness",.015)
    elif seat["kind"]=="hole_vertical":
        xyz[2]+=.5*spec.get("head_height",spec.get("thickness",.01))
    scores=[]
    for mask,cam in zip(goal_masks,goal_cameras):
        pt=cam.pixels(xyz[None])[0]
        depth=(xyz-cam.base_from_optical[:3,3])@cam.base_from_optical[:3,2]
        if depth<=0 or not np.all((pt>2)&(pt<[637,357])):continue
        size=max(3.,radius*cam.K[0,0]/depth)
        x,y=np.rint(pt).astype(int)
        k=int(np.ceil(size))
        a,b=max(0,x-k),max(0,y-k)
        patch=mask[b:min(y+k+1,360),a:min(x+k+1,640)]
        yy,xx=np.indices(patch.shape)
        weight=np.exp(-((xx+a-pt[0])**2+(yy+b-pt[1])**2)/(size**2))
        match=patch==KINDS.index(part["kind"])+1
        scores.append(float(np.sum(weight*(.65*(patch>0)+.35*match))/weight.sum()))
    return max(scores,default=0.)


def described_size(phrase, noun):
    match=re.search(r"\b(small\w*|short\w*|thin\w*|tiny|tinier|tiniest|narrow\w*|slim\w*|light(?:er|est)?|little|medium|middle|mid[- ]sized|larg\w*|long\w*|big\w*|wid(?:e|er|est)|tall\w*|thick\w*|fat(?:ter|test)?|heavy|heavier|heaviest)(?:[- ]sized)?\s+(?:(?:hex|vertical|matching|standing)\s+)?(?:"+noun+r")\b",phrase)
    if not match:
        return None
    adjective=match.group(1)
    if adjective.startswith(("small","short","little","thin","tin","narrow","slim","light")):return "small"
    if adjective.startswith(("medium","middle","mid")):return "middle"
    return "large"


def ordered_size(values, which):
    sizes=sorted(set(values))
    return sizes[0] if which=="small" else sizes[-1] if which=="large" else sizes[len(sizes)//2]


def standing_destination(phrase):
    # A description of the starting bolt is also common in tray instructions.
    phrase=re.sub(r"\b(?:upright|vertical|inverted|standing|head down|upside down)\s+"
                  r"(?:(?:small|large|smaller|larger|m\d+)\s+)?bolts?\b","bolt",phrase)
    phrase=re.sub(r"\bbolt\s+(?:(?:that|which)\s+is\s+|currently\s+)"
                  r"(?:standing(?:\s+on its head)?|upright|vertical|inverted)\b","bolt",phrase)
    phrase=re.sub(r"\b(?:not|never)\s+(?:be\s+)?(?:stand(?:ing)?|upright|vertical(?:ly)?|inverted)\b","",phrase)
    return bool(re.search(r"\bstand(?:ing)?\b|\bupright\b|on (?:its|the) head|\bhead down\b|"
                          r"\bupside down\b|\bvertical(?:ly)?\b|\bon end\b|\binverted\b",phrase))


def unresolved_after_images(missing, plans, parts):
    if not missing:
        return missing
    by_id={p["id"]:p["kind"] for p in parts}
    available=[by_id[g["part"]] for g in plans if g.get("image_verified")]
    remaining=[]
    for phrase in missing:
        kinds=[k for k,_ in clauses(phrase) if k]
        if len(kinds)==1 and kinds[0] in available:
            available.remove(kinds[0])
        elif not kinds and len(missing)==1 and len(available)==1:
            available.clear()
        else:
            remaining.append(phrase)
    return remaining


def fits(part,seat):
    dims=part["dimensions"]
    if seat["kind"]=="hole_vertical":
        diameter=seat["diameter"]
        if part["kind"]=="washer":
            return dims["outer_diameter"]>diameter+2*seat["chamfer"]
        return (part["kind"]=="bolt" and dims["diameter"]<diameter<dims["across_flats"]
                and dims["length"]<=seat["top_z_base"]-seat["floor_z_base"]+1e-7)
    if seat["kind"]=="hex_pocket":
        # A hex turned two degrees must fit between the opposing pocket flats.
        return part["kind"]=="nut" and dims["across_flats"]*(np.cos(np.deg2rad(2))+np.sin(np.deg2rad(2))/np.sqrt(3))<seat["across_flats"]
    return True


def ground(sentence,parts,seats,current_masks,goal_masks,current_cameras,goal_cameras):
    plan=[]
    used=set()
    missing=[]
    scope=re.match(r"\s*of (?:the )?(smallest|largest|shortest|longest) and (?:the )?(smallest|largest|shortest|longest) (bolts|nuts|washers),\s*",sentence.lower())
    requests=clauses(sentence[scope.end():] if scope else sentence)
    movement={}
    for p in parts:
        shifts=[disappeared(p,current_cameras[i],current_masks[i],goal_masks[i])
                for i in (1,2) if p["refs"][i]>=0 or p.get("method")=="source_ring_change"]
        visible=[x for x in shifts if x is not None]
        movement[p["id"]]=float(np.mean(visible)) if visible else 0.
    def infer(part):
        blocked={g["seat"] for g in plan if g["seat"] not in (None,"tray")}
        return visual_goal(part,seats,parts,fits,current_masks,goal_masks,goal_cameras,blocked)
    expanded=[]
    for kind,phrase in requests:
        count=1
        if kind:
            subject=re.search(r"\b"+kind+r"(s?)\b",phrase)
            if subject[1] or re.search(r"\b(?:each|every|both|all)\b",phrase[:subject.start()]):
                count=max(1,sum(p["kind"]==kind for p in parts))
                if re.search(r"\b(?:both|two)\b",phrase[:subject.start()]):count=2
                elif re.search(r"\bthree\b",phrase[:subject.start()]):count=3
        expanded.extend([(kind,phrase)]*count)
    washer_ids={p["id"] for p in parts if p["kind"]=="washer"}
    for index,(kind,phrase) in enumerate(expanded):
        # A tray used as a landmark in a source or support selector is not the destination.
        destination=re.sub(r"\b(?:near\w*|clos\w*|far\w*|furth\w*)(?:\s+(?:bolt|nut|washer))?\s+(?:(?:from|to)\s+)?(?:the\s+)?(?:tray|robot)\b","",phrase)
        family="tray" if "tray" in destination and not re.search(r"hole|bore|pocket",destination) else (
            "hex_pocket" if "pocket" in destination or "recess" in destination else "hole_vertical" if re.search(r"hole|bore",destination) else None)
        if family is None and kind in ("bolt","nut","washer"):
            generic=re.search(r"\b(?:its(?: matching)?|matching|smallest|middle|largest|\d+\s*mm)\s+(?:opening|seat|socket|slot)\b|\b(?:opening|seat|slot|socket)\s+sized for it\b",destination)
            if generic:
                family="hex_pocket" if kind=="nut" else "hole_vertical"
        washer_on=(kind=="washer" and "bolt" in phrase and re.search(r"on|over|around|onto|shank",phrase) and family is None)
        pronoun=kind=="bolt" and re.search(r"\bthrough it\b",phrase)
        previous=expanded[index-1] if index else (None,None)
        antecedent=None
        if pronoun and previous[0]=="washer" and plan:
            prior=plan[-1]
            if (prior["clause"]==previous[1] and prior["part"] in washer_ids
                    and seats.get(prior["seat"],{}).get("kind")=="hole_vertical"):
                antecedent=prior
        through_washer=kind=="bolt" and "through" in phrase and ("washer" in phrase or antecedent is not None)
        if through_washer and family is None:
            family="hole_vertical"
        candidates=[p for p in parts if (kind is None or p["kind"]==kind) and p["id"] not in used]
        def size(p):
            s=p["dimensions"]
            return s.get("length",s.get("across_flats",s.get("outer_diameter",0)))
        peers=[p for p in parts if p["kind"]==kind]
        sizes=sorted({size(p) for p in peers})
        if scope and kind==scope[3][:-1] and sizes:
            allowed={sizes[0] if a in ("smallest","shortest") else sizes[-1] for a in scope.group(1,2)}
            candidates=[p for p in candidates if size(p) in allowed]
        if kind and sizes:
            ordinal=re.search(r"\bsecond[ -](smallest|shortest|largest|longest) "+kind+r"\b",phrase)
            if ordinal and len(sizes)>=2:
                target=sizes[1] if ordinal[1] in ("smallest","shortest") else sizes[-2]
                candidates=[p for p in candidates if size(p)==target]
            if re.search(r"\bneither (?:the )?(?:largest|smallest|longest|shortest) nor (?:the )?(?:largest|smallest|longest|shortest)\b",phrase):
                candidates=[p for p in candidates if size(p) not in (sizes[0],sizes[-1])]
            excluded=re.search(r"\bneither m(\d+) nor m(\d+)\b",phrase)
            if excluded:
                candidates=[p for p in candidates if not any(re.search(r"_m"+n+r"(?:x|$)",p["catalogue"]) for n in excluded.groups())]
            neg=re.search(r"\b(?:is not|isn't|other than) (?:the )?(smallest|largest|shortest|longest|middle|m\d+)\b",phrase)
            if neg:
                word=neg[1]
                if word.startswith("m") and word[1:].isdigit():
                    candidates=[p for p in candidates if not re.search(r"_m"+word[1:]+r"(?:x|$)",p["catalogue"])]
                else:
                    omit=sizes[len(sizes)//2] if word=="middle" else sizes[0] if word in ("smallest","shortest") else sizes[-1]
                    candidates=[p for p in candidates if size(p)!=omit]
        if not candidates and re.search(r"\b(?:rest|remaining)\b",phrase):
            continue
        if not candidates:
            missing.append(phrase)
            continue
        language_scores={}
        def rank(p):
            peer_sizes=[size(q) for q in candidates]
            metric=0.
            noun=p["kind"]
            named=re.search(r"\b(?:m(\d+)(?:x\d+)?|(\d+)\s*mm)\s+"+noun+r"\b|\b"+noun+r"\s+m(\d+)\b",phrase)
            if named:
                thread=next(x for x in named.groups() if x)
                if re.search(r"_m"+thread+r"(?:x|$)",p["catalogue"]):metric+=3.
            source_size=described_size(phrase,noun)
            if source_size and size(p)==ordered_size(peer_sizes,source_size):metric+=2.
            location=re.search(noun+r"\s+(?:that is\s+)?(near\w*|clos\w*|far\w*|furth\w*)\s+(?:(?:from|to)\s+)?(?:the\s+)?(tray|robot)",phrase)
            if location is None:
                location=re.search(r"\b(near\w*|clos\w*|far\w*|furth\w*)\s+"+noun+r"\s+(?:(?:from|to)\s+)?(?:the\s+)?(tray|robot)",phrase)
            if location:
                origin=seats["tray"]["centre_base"][:2] if location[2]=="tray" else [0,0]
                d=[np.linalg.norm(q["pos"][:2]-origin) for q in candidates]
                extreme=max(d) if location[1].startswith(("far","furth")) else min(d)
                metric+=2. if abs(np.linalg.norm(p["pos"][:2]-origin)-extreme)<.002 else 0.
            side=re.search(r"\b(leftmost|rightmost|frontmost|backmost|rearmost|left|right|front|back)\s+"+noun+r"\b",phrase)
            if side is None:
                side=re.search(noun+r"\s+(?:on|at|in|to) (?:the )?(left|right|front|back)\b",phrase)
            if side:
                # Robot faces +x. Left is +y and front is farther along +x.
                word=side[1]
                axis=int(word.startswith(("left","right")))
                extreme=(max if word.startswith(("left","front")) else min)(q["pos"][axis] for q in candidates)
                metric+=1.25 if abs(p["pos"][axis]-extreme)<.002 else 0.
            # A missing or spurious peer makes relative-size ranks ambiguous.
            # A clear disappearance at the source can resolve that ambiguity.
            language_scores[p["id"]]=metric
            return metric+2.5*movement[p["id"]]+.65*p["score"]+.15*min(2,p["views"]-1)
        part=max(candidates,key=rank)
        kind=part["kind"]
        if re.match(r"(?:do not|don't|leave|ignore|avoid)\b",phrase) and (family is None or re.match(r"(?:do not|don't|ignore|avoid)\b",phrase)):
            used.add(part["id"])
            continue
        if family is None and not washer_on:
            inferred=infer(part) if movement[part["id"]]>.4 else None
            if inferred is None:
                missing.append(phrase)
            else:
                plan.append(inferred)
                used.add(part["id"])
            continue
        item=dict(part=part["id"],seat=None,on=None,pose=None,clause=phrase)
        best_language=max(language_scores.values())
        named=[p for p in candidates if language_scores[p["id"]]==best_language]
        if len(named)==1 and best_language>language_scores[part["id"]]:
            item["text_actor"]=named[0]["id"]
        if washer_on:
            supports=[p for p in parts if p["kind"]=="bolt" and p["rot"][2,0]<-.7]
            thread=re.search(r"\bm(\d+)(?:x\d+)?\s+(?:standing\s+)?bolt\b|\bbolt\s+m(\d+)\b",phrase)
            if thread:
                number=next(n for n in thread.groups() if n)
                supports=[p for p in supports if re.search(r"_m"+number+r"(?:x|$)",p["catalogue"])]
            adjective=described_size(phrase,"bolt")
            if supports and adjective:
                wanted=ordered_size([size(p) for p in supports],adjective)
                supports=[p for p in supports if size(p)==wanted]
            location=re.search(r"\bbolt\s+(?:that is\s+)?(near\w*|clos\w*|far\w*|furth\w*)\s+(?:(?:from|to)\s+)?(?:the\s+)?(tray|robot)\b",phrase)
            if location is None:
                location=re.search(r"\b(near\w*|clos\w*|far\w*|furth\w*)\s+(?:standing\s+)?bolt\s+(?:(?:from|to)\s+)?(?:the\s+)?(tray|robot)\b",phrase)
            if location and len(supports)>1:
                origin=seats["tray"]["centre_base"][:2] if location[2]=="tray" else [0.,0.]
                distances=sorted(((np.linalg.norm(p["pos"][:2]-origin),i) for i,p in enumerate(supports)),
                                 reverse=location[1].startswith(("far","furth")))
                if abs(distances[0][0]-distances[1][0])>=.03:
                    supports=[supports[distances[0][1]]]
            if len(supports)!=1:
                missing.append(phrase)
                continue
            item["on"]=supports[0]["id"]
        else:
            search=[s for s in seats.values() if s["kind"]==family]
            if family!="tray":
                adjective=described_size(phrase,"holes?|bores?|pockets?|recess(?:es)?|openings?|seats?|sockets?|slots?")
                dimension="diameter" if family=="hole_vertical" else "across_flats"
                named=re.search(r"\bm(\d+)\s+(?:hex\s+)?(?:bore|hole|pocket|recess)\b",phrase)
                measured=re.search(r"\b(\d+(?:\.\d+)?)\s*(?:mm|millimet(?:er|re)s?)\s+(?:hex(?:agonal)?\s+|vertical\s+)?(?:bore|hole|pocket|recess)\b",phrase)
                if named:
                    search=[s for s in search if s.get("intended_size")=="m"+named.group(1)]
                elif measured:
                    search=[s for s in search if abs(1000*s[dimension]-float(measured[1]))<.5]
                elif adjective and search:
                    wanted=ordered_size([s[dimension] for s in search],adjective)
                    search=[s for s in search if s[dimension]==wanted]
                elif through_washer and re.search(r"\b(?:that|same) (?:hole|bore)\b",phrase):
                    antecedents={antecedent["seat"]} if antecedent else {g["seat"] for g in plan if g["part"] in washer_ids and g["seat"]}
                    if len(antecedents)==1:
                        search=[s for s in search if s["id"] in antecedents]
                search=[s for s in search if fits(part,s)]
            if not search:
                inferred=infer(part) if movement[part["id"]]>.6 else None
                if inferred:
                    plan.append(inferred)
                    used.add(part["id"])
                else:missing.append(phrase)
                continue
            def seat_score(s):
                if family=="tray":return 1.
                bonus=0.
                if kind in ("nut","bolt") and re.search(r"\b(?:match\w*|own|fits? its size|sized for (?:it|them)|(?:its|their) (?:hex )?(?:holes?|bores?|pockets?|seats?|slots?|openings?|sockets?))\b",phrase):
                    ms=re.search(r"_m(\d+)",part["catalogue"])
                    if ms and s.get("intended_size")=="m"+ms.group(1):bonus+=1.1
                return bonus+goal_evidence(part,s,goal_masks,goal_cameras)
            picked=max(search,key=seat_score)
            item["seat"]=picked["id"]
            if kind=="bolt" and family=="tray" and standing_destination(phrase):
                item["pose"]="standing"
            if kind=="bolt" and family=="hole_vertical" and ("washer" in phrase or antecedent is not None):
                washers=[p for p in parts if p["kind"]=="washer"]
                assigned=[g["part"] for g in plan if g["seat"]==item["seat"] and any(w["id"]==g["part"] for w in washers)]
                if len(assigned)==1:item["on"]=assigned[0]
                elif len(washers)==1:item["on"]=washers[0]["id"]
                else:
                    missing.append(phrase)
                    continue
        used.add(part["id"])
        plan.append(item)
    # Recover a missing, unmentioned actor only when the stationary views show
    # it leaving its source and the goal foreground fits a distinct destination.
    named_kinds={kind for kind,_ in requests if kind}
    for p in sorted(parts,key=lambda p:-movement[p["id"]]):
        if p["id"] in used or p["kind"] in named_kinds or p["views"]<2 or movement[p["id"]]<.82:continue
        inferred=infer(p)
        if inferred is not None:
            inferred["unmentioned_actor"]=bool(named_kinds)
            plan.append(inferred)
            used.add(p["id"])
    if not plan and not missing:missing.append(sentence)
    # A bolt passing through a washer requires the washer seated over the same bore.
    for goal in list(plan):
        if not goal["seat"] or not goal["on"]:
            continue
        support=next((g for g in plan if g["part"]==goal["on"]),None)
        if support is None:
            support=dict(part=goal["on"],seat=goal["seat"],on=None,pose=None,clause=goal["clause"])
            plan.insert(plan.index(goal),support)
        elif support["seat"]!=goal["seat"]:
            missing.append(goal["clause"])
        elif plan.index(support)>plan.index(goal):
            plan.remove(support)
            plan.insert(plan.index(goal),support)
    return plan,missing
