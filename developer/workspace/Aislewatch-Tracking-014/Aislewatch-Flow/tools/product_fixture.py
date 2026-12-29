"""Deterministic software check with colored targets and labelled fixed zones."""
from pathlib import Path
import json
import numpy as np
from edge import vision


def create(directory):
    import cv2
    d=Path(directory)
    d.mkdir(exist_ok=True,parents=True)
    zones={"Shelf 1":[.04,.13,.29,.4],"Shelf 2":[.66,.13,.30,.40]}
    basket=[.32,.66,.36,.30]
    setup=dict(views=[dict(file="product-test.mp4",shelves=zones,basket=basket)])
    path=d/"product-test.json"
    if path.exists() or (d/"product-test.mp4").exists():
        raise FileExistsError("Choose a fresh directory.")
    def scene(t):
        a=np.full((360,640,3),(38,32,27),np.uint8)
        def label(text,x,y,color=(237,241,241),size=.46):
            cv2.putText(a,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
        label("AISLEWATCH   /   CONTROLLED TRACKING CHECK",27,24)
        label("2 ITEMS",535,24,(143,225,194))
        for n,(x,y,w,h) in {**zones,'Basket':basket}.items():
            left,top=round(x*640),round(y*360)
            right,bottom=left+round(w*640),top+round(h*360)
            color=(130,204,140) if n=="Basket" else (239,207,132)
            cv2.rectangle(a,(left,top),(right,bottom),color,1)
            label(n.upper(),left+9,top+18,color,.39)
        label("Test pattern",28,307,(198,198,182))
        label("No store footage",28,328,(198,198,182))
        for k,(x,y) in enumerate([(112+round(404*t),95),(112+round(196*t),153+round(143*t))]):
            color=[(23,81,206),(209,124,49)][k]
            cv2.rectangle(a,(x-19,y-21),(x+19,y+21),color,-1)
            cv2.rectangle(a,(x-16,y-15),(x+16,y-6),[(126,219,244),(205,205,90)][k],-1)
            label(str(k+1),x-5,y+14,(252,246,228),.52)
        return cv2.cvtColor(a,cv2.COLOR_BGR2YUV_I420).tobytes()
    vision._encode([scene(t) for t in [0]*7+[i/11 for i in range(1,12)]+[1]*10],d/"product-test.mp4")
    path.write_text(json.dumps(setup,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    import sys
    create(sys.argv[1])
