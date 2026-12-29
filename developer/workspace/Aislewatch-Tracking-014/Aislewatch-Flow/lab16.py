"""Guided engineering transfer study. Marked development videos only."""
import csv,json,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from aisle16.history import assisted
from aisle16.baseline import ROOT
from aisle16.engine import Zone
from tools.pilot_regression import read,write,digest
import cv2 as cv
def lab(media,path):
    cv.setNumThreads(1)
    path.mkdir(exist_ok=False,parents=True)
    def run(r):
        video=media/r['file']
        if digest(video)!=r['sha256']:raise ValueError('Wrong source video')
        # Broad counter plane, treated here as a display exclusively in the bench test.
        zones=[Zone('workbench','shelf',(.05,.65,.95,1.))]
        return assisted(r,video,zones,path/(r['case']+'.json'))
    with ThreadPoolExecutor(3) as pool:rows=list(pool.map(run,read(Path(sys.argv[3]) if len(sys.argv)>3 else ROOT/'lab_tracks.csv')))
    write(path/'tracking.csv',rows)
if __name__=='__main__':lab(Path(sys.argv[1]),Path(sys.argv[2]))
