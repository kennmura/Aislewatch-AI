"""T17-3. Compare coherent foreground before and after an overhead reach."""
import cv2 as cv
import numpy as np

S = 18
H, W = S*3, S*5


def appearance(im, base):
    """Only use connected foreground near the shelf, relative to a neutral view."""
    diff = cv.GaussianBlur(cv.absdiff(im,base), (3,3), 0)
    fg = (diff.max(2) > 27).astype("uint8")
    fg = cv.morphologyEx(fg, cv.MORPH_OPEN, np.ones((3,3),np.uint8))
    b,g,r = cv.split(im.astype("float32"))
    gray = cv.cvtColor(im,cv.COLOR_BGR2GRAY)
    smooth = cv.GaussianBlur(gray,(3,3),0).astype("float32")
    edge = (cv.Canny(gray,40,100)>0)
    sharp = np.abs(cv.Laplacian(smooth,cv.CV_32F))
    chroma = np.maximum.reduce([b,g,r])-np.minimum.reduce([b,g,r])
    energy = np.stack([fg, edge, np.minimum(1,sharp/45), smooth/255, (smooth/255)**2,
                       (smooth>193), (smooth<49), chroma/255, (chroma>103),
                       (b>r+20), (g>r+15), (r>g+68), (r>b+100),
                       (b>g+38), ((chroma<43)&(smooth>155))], axis=2)
    energy *= fg[:,:,None]
    patch = cv.boxFilter(energy, -1, (S,S), borderType=cv.BORDER_CONSTANT)
    variance = np.sqrt(np.maximum(0,patch[:,:,4]*patch[:,:,0]-patch[:,:,3]**2))
    patch[:,:,4] = variance
    # Compare the most visually informative local foreground to its neighborhood.
    contrast = (patch[:,:,1]+patch[:,:,2]+variance+patch[:,:,5]
                +patch[:,:,8]+patch[:,:,9]+patch[:,:,10]+patch[:,:,14])
    strongest = int(contrast.argmax())
    peak = patch.reshape(-1,patch.shape[-1])[strongest]
    return np.r_[peak, patch.max((0,1)), patch.mean((0,1)), contrast.max()]


def signature(before, after):
    a,b = map(lambda seq:np.mean(seq,axis=0), (before,after))
    return np.r_[a, b, b-a, np.max(after,axis=0)-np.max(before,axis=0)]


def merge(first, second):
    """Fuse contact records only, never labels, coordinates of identities or scores."""
    events = [dict(x=float(r["x"]), begin=r["start"], end=r["last"],
                   seconds=r["seconds"], contact=True, tip=False) for r in second]
    for item in first:
        x,t = item["point"][0],item["seconds"]
        valid = [(abs(e["end"]-t)+5*abs(e["x"]-x),i) for i,e in enumerate(events)
                 if e["begin"]-.5 <= t <= e["end"]+.5 and abs(e["x"]-x) < .09]
        if valid:
            event = events[min(valid)[1]]
            event["tip"] = True
            event["end"] = max(event["end"],t)
        else:
            events.append(dict(x=x,begin=t-.6,end=t,seconds=t,contact=False,tip=True))
    return sorted(events,key=lambda r:r["seconds"])
