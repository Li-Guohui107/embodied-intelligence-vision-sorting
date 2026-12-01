from collections import Counter
BINS={"red":(90.,325.),"green":(235.,325.),"blue":(380.,325.),"yellow":(525.,325.)}
def assign_tasks(ds,cal):
    out=[]
    for i,d in enumerate(ds,1):
        x,y=cal.image_to_world(d.center_px); bx,by=BINS[d.label]
        out.append({"object_id":i,"label":d.label,"pick_mm":[round(x,2),round(y,2)],"place_mm":[bx,by],"score":round(d.score,3),"status":"planned"})
    return out
def summarize(tasks):
    c=Counter(t["label"] for t in tasks); return {"total_objects":len(tasks),"by_class":dict(sorted(c.items()))}
