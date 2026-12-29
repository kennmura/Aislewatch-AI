"""Development-only bridge to configured shelf and basket zones for guided checks."""
from edge.markers import valid_route
from .area import assess,require

def divide(areas):
    out={}
    for key,box in areas.items():
        x,y,u,v=box
        out[key]=box
        out[key+'.left']=(x,y,(x+u)/2,v)
        out[key+'.right']=((x+u)/2,y,u,v)
    require(len(out)==3*len(areas))
    return out

def configured(route):
    require(isinstance(route,(list,tuple)) and all(type(x) in (float,int) and abs(x)<=1 for x in route))
    require(valid_route(route))
    areas={}
    for i in range(0,len(route),4):
        x,y,w,h=route[i:i+4]
        u=x+w; v=y+h
        require(u<=1+1e-12 and v<=1+1e-12)
        areas['basket' if i+4==len(route) else 'shelf.'+str(1+i//4)]=(x,y,min(u,1),min(v,1))
    return areas

def diagnostic(frames,route,fps,seconds):
    return assess(frames,divide(configured(route)),fps,seconds)
