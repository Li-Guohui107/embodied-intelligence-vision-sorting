import argparse,webbrowser
from pathlib import Path
def open_sim():
    candidates=[Path.cwd()/"web"/"index.html",Path(__file__).resolve().parents[2]/"web"/"index.html"]
    for path in candidates:
        if path.is_file():
            webbrowser.open(path.resolve().as_uri())
            print(f"Simulation: {path.resolve()}")
            return
    raise SystemExit("web/index.html not found")
def main():
    p=argparse.ArgumentParser(description="Vision-guided sorting pipeline")
    p.add_argument("--mode",choices=["demo","image","sim"],default="demo")
    p.add_argument("--image")
    p.add_argument("--output",default="outputs")
    a=p.parse_args()
    if a.mode=="sim":
        open_sim()
        return
    import cv2
    from .pipeline import run_pipeline
    im=None
    if a.mode=="image":
        if not a.image: p.error("--image required")
        im=cv2.imread(a.image)
        if im is None: p.error("cannot read image")
    run_pipeline(im,a.output)
if __name__=="__main__": main()
