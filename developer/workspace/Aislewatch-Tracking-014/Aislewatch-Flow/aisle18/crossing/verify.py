"""Recompute archived research results, without loading any video or training set."""
from .__main__ import STUDY,verify
from . import flow,consensus,origin
if __name__=="__main__":
    verify(STUDY/"fit",STUDY/"replay")
    flow.verify(STUDY/"flow")
    consensus.verify(STUDY/"joint")
    origin.score(STUDY/"origin",True)
