"""Operator-guided short-range motion overlay. No automatic item decisions.

The operator selects a product on the current frame. A local optical flow
estimate proposes where to look next. Every point after the mark is provisional.
"""
from contextlib import closing
import csv
from itertools import islice
from math import hypot
from pathlib import Path
from threading import Event
import numpy as np
from . import vision, track_clips

W,H,FPS=vision.W,vision.H,vision.FPS
HORIZON=2*FPS


def load_frames(file,start,limit):
    path=track_clips._local(file)
    skip=track_clips._ticks(start,0,60)
    count=track_clips._ticks(limit,1,24)
    with closing(vision._frames(str(path),False,Event())) as frames:
        data=list(islice(frames,skip,skip+count))
    if len(data)<2:
        raise ValueError("At least two visible frames are required.")
    return data


def _gray(raw):
    if len(raw)!=vision.NBYTES:
        raise ValueError("Unexpected picture dimensions.")
    return np.frombuffer(raw,dtype=np.uint8,count=W*H).reshape(H,W)


def follow(frames,index,box):
    """Run up to two seconds forward. Stop on disagreement or a camera cut."""
    import cv2
    x,y,w,h=map(float,box)
    if not (type(index) is int and 0<=index<len(frames) and 8<=w<=165 and 8<=h<=165
            and 0<=x<=W-w and 0<=y<=H-h):
        raise ValueError("Mark the visible item with a box 8–165 pixels per side.")
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    previous=_gray(frames[index])
    path={index:(x,y,w,h)}
    for j in range(index+1,min(len(frames),index+HORIZON+1)):
        current=_gray(frames[j])
        if (cv2.absdiff(current,previous)>36).mean()>.40:
            break
        # Consensus of a central grid. Reject vectors that cannot be traced
        # back to their original support. Avoid averaging unrelated edges.
        a,b=np.meshgrid(np.linspace(x+.17*w,x+.83*w,9),
                        np.linspace(y+.17*h,y+.83*h,9))
        px,py=np.rint(a).astype(int),np.rint(b).astype(int)
        flow=dis.calc(previous,current,None)[py,px]
        rx=np.rint(px+flow[:,:,0]).astype(int)
        ry=np.rint(py+flow[:,:,1]).astype(int)
        inverse=dis.calc(current,previous,None)[ry.clip(0,H-1),rx.clip(0,W-1)]
        ok=np.linalg.norm(flow+inverse,axis=2)<max(3,.22*min(w,h))
        if ok.sum()<24:
            break
        dx,dy=map(float,np.median(flow[ok],axis=0))
        if hypot(dx,dy)>min(104,3*max(w,h)) or not (0<=x+dx<=W-w and 0<=y+dy<=H-h):
            break
        x+=dx
        y+=dy
        path[j]=(x,y,w,h)
        previous=current
    return path


def save(path,points,marks,start,outcome,decision_frame):
    if outcome not in ("basket","shelf","held","unclear","false_pickup"):
        raise ValueError("Select a review outcome.")
    if not marks or not set(marks).issubset(points):
        raise ValueError("Draw a product box first.")
    with track_clips._local(path).open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["clip_s","video_s","x","y","w","h","source","operator_outcome",
                         "decision_video_s"])
        for i,(x,y,w,h) in sorted(points.items()):
            writer.writerow([i/FPS,round(start+i/FPS,2),round(x/W,6),round(y/H,6),round(w/W,6),round(h/H,6),
                             "operator" if i in marks else "motion",outcome,round(start+decision_frame/FPS,2)])


def window(root,frames,start):
    """A local scrubber for correcting a drifting box or bridging an obstruction."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from PIL import ImageTk
    top=tk.Toplevel(root)
    top.title("Follow one marked product")
    top.resizable(False,False)
    base=ttk.Frame(top,padding=12)
    base.pack()
    ttk.Label(base,text="Find the pickup and drag a box around the item. Step forward and redraw if the outline drifts.").pack(anchor="w")
    canvas=tk.Canvas(base,width=W,height=H,highlightthickness=0,bg="#142533",cursor="crosshair")
    canvas.pack(pady=6)
    line=ttk.Frame(base)
    line.pack(fill="x")
    info=tk.StringVar()
    state=tk.StringVar(value="unclear")
    estimate=tk.BooleanVar(value=False)
    marks,points={},{}
    drag=None

    def draw(*_):
        i=slider.get()
        canvas.delete("all")
        canvas.photo=ImageTk.PhotoImage(vision._rgb(frames[i]))
        canvas.create_image(0,0,image=canvas.photo,anchor="nw")
        text="No outline"
        if i in marks or (i in points and estimate.get()):
            x,y,w,h=points[i]
            manual=i in marks
            text="Your mark" if manual else "Motion estimate. Verify visually"
            canvas.create_rectangle(x,y,x+w,y+h,width=2,outline="#62ffd7" if manual else "#ffcc42")
        info.set(f"Video {start+i/FPS:.1f} s   |   {text}")

    def step(d):
        slider.set(min(len(frames)-1,max(0,slider.get()+d)))
        draw()

    def begin(e):
        nonlocal drag
        drag=(e.x,e.y,slider.get())

    def move(e):
        if drag is not None:
            canvas.delete("drag")
            canvas.create_rectangle(*drag[:2],e.x,e.y,outline="#62ffd7",width=2,tags="drag")

    def end(e):
        nonlocal drag
        if drag is None:
            return
        x,y,i=drag
        drag=None
        canvas.delete("drag")
        if i!=slider.get():
            return
        X,Y=max(0,min(W,e.x)),max(0,min(H,e.y))
        box=(min(x,X),min(y,Y),abs(X-x),abs(Y-y))
        try:
            if not (8<=box[2]<=165 and 8<=box[3]<=165):
                raise ValueError("Draw an item box 8–165 pixels per side.")
            updated=follow(frames,i,box) if estimate.get() else {i:box}
        except ValueError as exc:
            return messagebox.showerror("Mark the product",str(exc),parent=top)
        # A correction replaces subsequent estimates up to the next manual mark.
        boundary=min((k for k in marks if k>i),default=len(frames))
        for k in range(i,boundary):
            points.pop(k,None)
        points.update({k:v for k,v in updated.items() if k<boundary})
        marks[i]=box
        state.set("unclear")
        draw()

    def export():
        if marks and slider.get()<min(marks):
            return messagebox.showinfo("Choose a later frame","Review the item after its first mark.",parent=top)
        if not marks:
            return messagebox.showinfo("Select a product","Draw a product outline before saving.",parent=top)
        out=filedialog.asksaveasfilename(parent=top,title="Save to a new CSV",defaultextension=".csv",
                                        filetypes=[("CSV","*.csv")],confirmoverwrite=False)
        if out:
            try:
                save(Path(out),points if estimate.get() else marks,marks,start,state.get(),slider.get())
            except FileExistsError:
                return messagebox.showerror("File exists","Choose a fresh file name.",parent=top)
            except (OSError,ValueError) as exc:
                return messagebox.showerror("Save failed",str(exc),parent=top)
            info.set("Review saved locally. Close this window when finished.")

    def reset():
        marks.clear()
        points.clear()
        state.set("unclear")
        draw()

    ttk.Button(line,text="Back",command=lambda:step(-1)).pack(side="left")
    slider=tk.Scale(line,from_=0,to=len(frames)-1,orient="horizontal",showvalue=False,command=draw,length=455)
    slider.pack(side="left",padx=5)
    ttk.Button(line,text="Next",command=lambda:step(1)).pack(side="right")
    ttk.Label(base,textvariable=info).pack(anchor="w",pady=6)
    ttk.Checkbutton(base,text="Estimate motion for 2 seconds after each new mark (experimental, may drift)",
                    variable=estimate,command=draw).pack(anchor="w",pady=(0,6))
    controls=ttk.Frame(base)
    controls.pack(fill="x")
    ttk.Label(controls,text="Your observation").pack(side="left")
    ttk.Combobox(controls,textvariable=state,values=("unclear","shelf","basket","held","false_pickup"),
                 width=14,state="readonly").pack(side="left",padx=8)
    ttk.Button(controls,text="Save review CSV",command=export).pack(side="right")
    ttk.Button(controls,text="New item",command=reset).pack(side="right",padx=6)
    ttk.Label(base,wraplength=630,text="Follow one item at a time. Select shelf for any shelf location. Save at the frame that shows release. If the item disappears, leave it unclear. Save before starting another item.").pack(anchor="w",pady=6)
    for key,fn in (("<Button-1>",begin),("<B1-Motion>",move),("<ButtonRelease-1>",end)):
        canvas.bind(key,fn)
    draw()
