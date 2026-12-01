from pathlib import Path
import json,cv2,numpy as np,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .scene import make_demo_scene
from .perception import ColorObjectDetector
from .calibration import PlanarCalibrator
from .planning import assign_tasks,summarize,BINS
from .robot import Planar2LinkArm
def run_pipeline(image=None,output_dir="outputs"):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    if image is None: image=make_demo_scene()
    cv2.imwrite(str(out/"01_synthetic_scene.png"),image)
    det,_=ColorObjectDetector().detect(image); cv2.imwrite(str(out/"02_detection_result.png"),ColorObjectDetector().annotate(image,det))
    cal=PlanarCalibrator.demo(*image.shape[1::-1]); tasks=assign_tasks(det,cal); arm=Planar2LinkArm()
    for t in tasks:
        try: t["actions"]=arm.plan_task(t)
        except ValueError as e: t["status"]="unreachable"; t["planning_error"]=str(e)
    colors={"red":"red","green":"green","blue":"blue","yellow":"gold"}
    fig,ax=plt.subplots(figsize=(10,6)); ax.set(xlim=(0,600),ylim=(380,0),title="Detected objects and sorting bins",xlabel="Table X (mm)",ylabel="Table Y (mm)"); ax.set_aspect("equal")
    for t in tasks:
        x,y=t["pick_mm"]; ax.scatter(x,y,s=100,color=colors[t["label"]],edgecolor="black"); ax.annotate(t["label"],(x,y),xytext=(5,5),textcoords="offset points",fontsize=8)
    for label,(x,y) in BINS.items(): ax.scatter(x,y,marker="s",s=180,color=colors[label],edgecolor="black"); ax.text(x,y+22,label+" bin",ha="center",fontsize=8)
    ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(out/"03_world_coordinates.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,7)); ax.set(xlim=(-820,820),ylim=(-80,820),title="Robot sorting keyframes (2-link model)",xlabel="X (mm)",ylabel="Y (mm)"); ax.set_aspect("equal"); ax.grid(alpha=.2); ax.scatter([0],[0],marker="s",s=100,color="black",label="Base")
    for t in tasks:
        if t["status"]!="planned": continue
        for a in t["actions"]:
            q=np.deg2rad(a["joint_angles_deg"]); e=[arm.l1*np.cos(q[0]),arm.l1*np.sin(q[0])]; z=arm.forward(q); ax.plot([0,e[0],z[0]],[0,e[1],z[1]],color=colors[t["label"]],alpha=.13,lw=1.3)
    ax.legend(); fig.tight_layout(); fig.savefig(out/"04_robot_sorting_sequence.png",dpi=180); plt.close(fig)
    s=summarize(tasks); fig,ax=plt.subplots(figsize=(8,5)); labels=["red","green","blue","yellow"]; vals=[s["by_class"].get(k,0) for k in labels]; ax.bar(labels,vals); ax.set(title="Sorting results by category",xlabel="Object category",ylabel="Detected object count"); ax.grid(axis="y",alpha=.2); fig.tight_layout(); fig.savefig(out/"05_sorting_summary.png",dpi=180); plt.close(fig)
    report={"pipeline":"vision-guided robotic sorting","coordinate_system":"tabletop millimeters","calibration_reprojection_rmse_mm":cal.reprojection_rmse(),"detections":[d.to_dict() for d in det],"tasks":tasks,"summary":s,"notes":["HSV baseline, not general semantic detection.","Score is heuristic, not calibrated probability.","Kinematic plan only; no collision or hardware control."]}
    (out/"detections_and_plan.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8"); print(f"Detected {len(det)} objects; planned {sum(t['status']=='planned' for t in tasks)} tasks."); return report
