import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
from matplotlib.colors import LogNorm

def plotImage(image,config,vmin=0.5):
  if config.show_colormap == True:
    fig,ax = plt.subplots(figsize=(4.096*3,2.304*3))
    cmap = cm.get_cmap(config.colormap_name).copy()
    if config.colormap_name == "viridis":
      cmap.set_under("white")
    elif config.colormap_name =="afmhot":
      cmap.set_under("black")
    else:
      cmap.set_under("white")

    im = ax.imshow(image,vmin=vmin,vmax=config.camera_well_depth,cmap=cmap,origin="lower")
    #xs,ys = np.nonzero(image)
    #plt.scatter(xs,ys,color="red",s=2)
    
    fig.colorbar(im)

  if config.show_vectors==True:
    print("TODO")

  fig.tight_layout()
  plt.show()