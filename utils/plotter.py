import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np

def plotImage(image):
  fig,ax = plt.subplots(figsize=(4.096*3,2.304*3))
  cmap = cm.get_cmap("afmhot").copy()
  cmap.set_under("black")
  print(image.shape)
  im = ax.imshow(image,vmin=0.5,vmax=2000,cmap=cmap,origin="lower")
  #xs,ys = np.nonzero(image)
  #plt.scatter(xs,ys,color="red",s=2)
  fig.colorbar(im)
  plt.show()