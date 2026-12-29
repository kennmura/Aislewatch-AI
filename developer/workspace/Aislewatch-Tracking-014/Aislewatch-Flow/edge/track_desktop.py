"""Run with python -m edge.track_desktop. Local, supervised short-clip review."""
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
from queue import SimpleQueue, Empty
from tempfile import TemporaryDirectory, gettempdir
from threading import Event, Thread

from . import item_tracks, track_clips, vision

SHELVES = tuple(f"Shelf {i}" for i in range(1,6))
TOOLS = (*SHELVES,"Basket","Product")
W,H = vision.W,vision.H


def seconds(text,low,high):
    try:
        return track_clips._ticks(float(text),low,high)/vision.FPS
    except (ValueError,OverflowError):
        raise ValueError(f"Use {low} to {high} seconds in 0.2 second steps.") from None


def preview(file,offset):
    skip = track_clips._ticks(offset,0,60)
    with closing(vision._frames(str(track_clips._local(file)),False,Event())) as frames:
        for _ in range(skip+1):
            raw = next(frames,None)
            if raw is None:
                raise ValueError("Offset past the end of this recording.")
        return vision._rgb(raw)


@dataclass
class View:
    file: Path
    image: object
    offset: float = 0
    marks: list = field(default_factory=list)

    def config(self):
        shelves = {k:b for k,b in self.marks if k in SHELVES}
        basket = next((b for k,b in self.marks if k=="Basket"),None)
        products = [b for k,b in self.marks if k=="Product"]
        if not shelves:
            raise ValueError(f"Draw at least one shelf on {self.file.name}.")
        item_tracks.Tracker(shelves,basket,products)
        return dict(file=str(self.file),shelves=shelves,basket=basket,
                    products=products,offset_s=self.offset)

    def add(self,key,start,end):
        if key not in TOOLS or (key!="Product" and any(k==key for k,_ in self.marks)):
            raise ValueError("Choose an unused shelf number, Product, or undo the previous mark.")
        x,X = sorted(max(0,min(W,p[0])) for p in (start,end))
        y,Y = sorted(max(0,min(H,p[1])) for p in (start,end))
        self.marks.append((key,[x/W,y/H,(X-x)/W,(Y-y)/H]))
        try:
            self.config()
        except (vision.VisionError,ValueError):
            self.marks.pop()
            raise


def configuration(views,sync,duration):
    if not 1<=len(views)<=4:
        raise ValueError("Choose one to four clips.")
    if len(views)>1 and sync is not True:
        raise ValueError("Align the views and confirm that they show the same time.")
    return dict(views=[v.config() for v in views],synchronized=sync,
                duration_s=seconds(duration,1,24))


def export(config,parent,pose):
    parent = track_clips._local(parent)
    folder = parent/datetime.now().strftime("Aislewatch-%Y%m%d-%H%M%S-%f")
    with TemporaryDirectory(dir=track_clips._local(gettempdir())) as tmp:
        path = track_clips._local(tmp)/"views.json"
        with path.open("x",encoding="utf8") as f:
            json.dump(config,f)
        report = track_clips.run(path,folder,pose)
    return folder,report


def summary(report,folder):
    rows = report["suggestions"]
    pending = sum(r["state"]=="open" for r in rows)
    lines = [f'{report["duration_s"]:.1f} seconds reviewed across {len(report["views"])} view(s)',
             f'{len(rows)} possible pickups    |    {pending} unresolved',
             "Verify each placement against the original footage. Times start after trimming.",""]
    for view in report["views"]:
        prefix = f'View {view["index"]+1}'
        if view["interrupted"]:
            lines.append(f"{prefix} changed abruptly. Check alignment and use a single fixed shot.")
        if view.get("shelf_check"):
            lines.append(f'{prefix}   {view["shelf_check"]["reason"]}')
    if not rows:
        lines.append("No item path established. A pickup may have been missed.")
    for i,row in enumerate(rows,1):
        cameras = ", ".join(str(v+1) for v,_ in row["members"])
        dest = row["destination"] or "Destination unclear"
        lines += [f'{i}.  {row["start"]:.1f}s   {row["source"]}  →  {dest}    ·    View(s) {cameras}',
                  row["reason"],""]
    return "\n".join(lines+["","Saved summary.csv and tracks.json in",str(folder)])


def main():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox, scrolledtext
    from PIL import ImageTk

    root = tk.Tk()
    root.title("Aislewatch  |  Item review")
    root.resizable(False,False)
    base = ttk.Frame(root,padding=14)
    base.pack()
    top = ttk.Frame(base)
    top.pack(fill="x",pady=(0,10))
    mainrow = ttk.Frame(base)
    mainrow.pack()
    canvas = tk.Canvas(mainrow,width=W,height=H,bg="#132333",highlightthickness=0,cursor="crosshair")
    canvas.pack(side="left")
    right = ttk.Frame(mainrow,padding=(14,0,0,0))
    right.pack(side="left",fill="y")
    bottom = ttk.Frame(base)
    bottom.pack(fill="x",pady=(12,6))
    status = tk.StringVar(value="Choose one to four local recordings of the same scene.")
    ttk.Label(base,textvariable=status,wraplength=820).pack(anchor="w")
    controls = []
    views = []
    index = 0
    busy = False
    drag = None
    tool = tk.StringVar(value=SHELVES[0])
    offset = tk.StringVar(value="0")
    duration = tk.StringVar(value="24")
    sync,pose = tk.BooleanVar(),tk.BooleanVar()

    def control(widget,**kw):
        controls.append(widget)
        widget.pack(**kw)
        return widget

    def warn(exc):
        messagebox.showerror("Aislewatch",str(exc),parent=root)

    def background(fn,done):
        nonlocal busy
        if busy:
            return
        busy = True
        for w in controls:
            w.state(["disabled"])
        status.set("Processing locally. Keep this window open.")
        queue = SimpleQueue()

        def task():
            try:
                queue.put((True,fn()))
            except Exception as exc:
                queue.put((False,str(exc)))

        def poll():
            nonlocal busy
            try:
                ok,data = queue.get_nowait()
            except Empty:
                root.after(75,poll)
                return
            busy = False
            for w in controls:
                w.state(["!disabled"])
            if ok:
                done(data)
            else:
                status.set("Processing stopped. Check the clip and settings.")
                warn(data)

        Thread(target=task).start()
        root.after(75,poll)

    def redraw():
        nonlocal drag
        drag = None
        canvas.delete("all")
        chooser["values"] = [f"{i+1}  {v.file.name}" for i,v in enumerate(views)]
        if not views:
            chooser.set("")
            canvas.photo = None
            canvas.create_text(W/2,H/2,text="Add a clip to mark the shelves",fill="white",font=("Segoe UI",15))
            return
        chooser.current(index)
        view = views[index]
        offset.set(str(view.offset))
        canvas.photo = ImageTk.PhotoImage(view.image)
        canvas.create_image(0,0,anchor="nw",image=canvas.photo)
        for k,(x,y,w,h) in view.marks:
            color = {"Basket":"#ffcc4a","Product":"#91ed88"}.get(k,"#46dcff")
            canvas.create_rectangle(x*W,y*H,(x+w)*W,(y+h)*H,outline=color,width=2)
            label = canvas.create_text(x*W+2,y*H+1,text=k,fill="#102638",anchor="nw")
            box = canvas.create_rectangle(*canvas.bbox(label),fill=color,outline="")
            canvas.tag_raise(label,box)
        status.set(f"View {index+1}   ·   {len(view.marks)} marks   ·   {view.file.name}")

    def switch(i):
        nonlocal index
        index = i
        tool.set(SHELVES[0])
        redraw()

    def aligned():
        if views and seconds(offset.get(),0,60)!=views[index].offset:
            raise ValueError("Apply your new offset first, or restore the previous value.")

    def add():
        try:
            aligned()
            paths = filedialog.askopenfilenames(title="Select local clips",parent=root)
            if not paths:
                return
            if len(paths)+len(views)>4:
                raise ValueError("Choose up to four views in total.")
            files = [track_clips._local(p) for p in paths]
            seen = [v.file for v in views]
            for p in files:
                if not p.is_file() or any(p.samefile(q) for q in seen):
                    raise ValueError("Use a different local video file per view.")
                seen.append(p)
        except (OSError,ValueError) as e:
            return warn(e)
        def added(data):
            first = len(views)
            views.extend(data)
            sync.set(False)
            switch(first)
        background(lambda:[View(p,preview(p,0)) for p in files],added)

    def remove():
        if views:
            views.pop(index)
            sync.set(False)
            switch(0)
            if not views:
                status.set("Choose a local recording.")

    def change(_):
        try:
            aligned()
        except ValueError as e:
            chooser.current(index)
            return warn(e)
        switch(chooser.current())

    def apply():
        if not views:
            return
        try:
            value = seconds(offset.get(),0,60)
        except ValueError as e:
            return warn(e)
        view = views[index]
        if value==view.offset:
            return
        if view.marks and not messagebox.askokcancel("Change first frame","Clear this view's marks and reload the first frame?"):
            offset.set(str(view.offset))
            return
        def changed(image):
            views[index] = View(view.file,image,value)
            sync.set(False)
            switch(index)
        background(lambda:preview(view.file,value),changed)

    def start(event):
        nonlocal drag
        if views and not busy:
            try:
                aligned()
                drag = (event.x,event.y)
            except ValueError as e:
                warn(e)

    def motion(event):
        if drag and not busy:
            canvas.delete("drag")
            canvas.create_rectangle(*drag,event.x,event.y,outline="white",width=2,dash=(4,3),tags="drag")

    def finish(event):
        nonlocal drag
        if not drag or busy:
            return
        point,drag = drag,None
        canvas.delete("drag")
        try:
            views[index].add(tool.get(),point,(event.x,event.y))
        except (ValueError,vision.VisionError) as e:
            return warn(e)
        sync.set(False)
        if tool.get() in SHELVES:
            used = {k for k,_ in views[index].marks}
            tool.set(next((k for k in SHELVES if k not in used),"Basket"))
        redraw()

    def undo(clear=False):
        if views and views[index].marks:
            sync.set(False)
            marks = views[index].marks
            key,_ = marks.pop()
            if clear:
                marks.clear()
            tool.set(SHELVES[0] if clear else key)
            redraw()

    def results(data):
        folder,report = data
        status.set(f"Results saved in {folder}")
        pop = tk.Toplevel(root)
        pop.title("Aislewatch  |  Placement suggestions")
        body = scrolledtext.ScrolledText(pop,wrap="word",width=74,height=19,padx=15,pady=12,font=("Segoe UI",10))
        body.pack(fill="both",expand=True)
        body.insert("1.0",summary(report,folder))
        body.configure(state="disabled")

    def inspect():
        try:
            from . import follow_mark
            aligned()
            if not views:
                raise ValueError("Add a local clip first.")
            view = views[index]
            length = seconds(duration.get(),1,24)
        except ValueError as exc:
            return warn(exc)
        background(lambda:follow_mark.load_frames(view.file,view.offset,length),
                   lambda frames:follow_mark.window(root,frames,view.offset))

    def run():
        try:
            aligned()
            cfg = configuration(views,sync.get(),duration.get())
        except (ValueError,vision.VisionError) as e:
            return warn(e)
        parent = filedialog.askdirectory(parent=root,mustexist=True,title="Choose parent for a new results folder")
        use_pose = pose.get()
        if parent:
            background(lambda:export(cfg,parent,use_pose),results)

    def button(frame,label,fn):
        control(ttk.Button(frame,text=label,command=fn),side="left",padx=(0,5))

    button(top,"Add clips",add)
    chooser = control(ttk.Combobox(top,state="readonly",width=32),side="left",padx=(0,5))
    chooser.bind("<<ComboboxSelected>>",change)
    button(top,"Remove view",remove)
    ttk.Label(top,text="Trim start (s)").pack(side="left",padx=5)
    control(ttk.Spinbox(top,textvariable=offset,from_=0,to=60,increment=.2,width=6),side="left",padx=5)
    button(top,"Apply",apply)
    ttk.Label(right,text="Draw on the first frame",font=("Segoe UI",11,"bold")).pack(anchor="w")
    control(ttk.Combobox(right,textvariable=tool,values=TOOLS,state="readonly",width=20),anchor="w",pady=8)
    edit = ttk.Frame(right)
    edit.pack(anchor="w")
    button(edit,"Undo",undo)
    button(edit,"Clear view",lambda:undo(True))
    for tip in ["1. Drag one to five shelf boxes. Match shelf numbers across views.",
                "2. Optionally mark the same fixed basket. Keep zones separate.",
                "3. Optional Product boxes limit tracking to those visible items on shelves."]:
        ttk.Label(right,text=tip,wraplength=200).pack(anchor="w",pady=6)
    control(ttk.Checkbutton(right,text="Use installed wrist model",variable=pose),anchor="w")
    control(ttk.Button(right,text="Follow one item manually",command=inspect),anchor="w",pady=6)
    ttk.Label(right,text="Scrub this view and mark an item at pickup. No zones needed.",wraplength=200).pack(anchor="w")
    control(ttk.Checkbutton(bottom,text="I aligned the views to the same moment and shelf numbers",variable=sync),side="left")
    ttk.Label(bottom,text="Limit (s)").pack(side="left",padx=6)
    control(ttk.Spinbox(bottom,textvariable=duration,from_=1,to=24,increment=.2,width=6),side="left",padx=5)
    control(ttk.Button(bottom,text="Review and save…",command=run),side="right")
    for event,fn in [("<Button-1>",start),("<B1-Motion>",motion),("<ButtonRelease-1>",finish)]:
        canvas.bind(event,fn)
    root.protocol("WM_DELETE_WINDOW",lambda:root.bell() if busy else root.destroy())
    redraw()
    root.mainloop()


if __name__=="__main__":
    main()
