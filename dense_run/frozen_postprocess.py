"""Instance extraction for the frozen tune-selected settings. No mask bridging."""
import cv2
import numpy as np

def extract_instances(probability,threshold=.30,min_area=200,confidence=.75):
    """Keep a connected component only when its mean probability passes confidence.

    The confidence filter keeps/removes whole components. It never fills gaps,
    dilates masks or uses annotations. Native pixel area is expected.
    """
    probability=np.asarray(probability,dtype=np.float32)
    count,labels,stats,_=cv2.connectedComponentsWithStats((probability>=threshold).astype(np.uint8),connectivity=8)
    areas=stats[:,cv2.CC_STAT_AREA]
    sums=np.bincount(labels.ravel(),weights=probability.ravel(),minlength=count)
    means=sums/np.maximum(areas,1)
    keep=(areas>=min_area)&(means>=confidence);keep[0]=False
    remap=np.zeros(count,np.int32);remap[keep]=np.arange(1,int(keep.sum())+1)
    return remap[labels],[dict(instance=i+1,area=int(areas[j]),mean_probability=float(means[j])) for i,j in enumerate(np.flatnonzero(keep))]
