import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
from matplotlib.colors import LogNorm

def plotImage(image,config,vmin=0.5,vmax=10000,log_scale=False):
  if config.show_colormap == True:
    max_x = 7.

    scale_factor = max_x/config.image_size_pixels[0]
    x_size = config.image_size_pixels[0]*scale_factor
    y_size = config.image_size_pixels[1]*scale_factor
    fig,ax = plt.subplots(figsize=(x_size,y_size))

    cmap = cm.get_cmap(config.colormap_name).copy()
    if config.colormap_name == "viridis":
      cmap.set_under("white")
    elif config.colormap_name =="afmhot":
      cmap.set_under("black")
    else:
      cmap.set_under("white")

    height_px, width_px = image.shape
    effective_pixel_size = config.pixel_size_um / config.magnification
    extent = [0, width_px * effective_pixel_size, 0, height_px * effective_pixel_size]

    if log_scale:
        image = np.where(image <= 0, 1e-10, image)
        im = ax.imshow(image, norm=LogNorm(vmin=vmin, vmax=vmax),
                      cmap=cmap, origin="lower", interpolation='none', extent=extent)
    else:
        im = ax.imshow(image, vmin=vmin, vmax=config.vmax,
                      cmap=cmap, origin="lower", extent=extent)
        
    #xs,ys = np.nonzero(image)
    #plt.scatter(xs,ys,color="red",s=2)
    fig.colorbar(im)

  ax.set_xlabel("x ("+chr(181)+"m)")
  ax.set_ylabel("y ("+chr(181)+"m)")

  if config.show_vectors==True:
    print("TODO")

  plt.show()

def stackPlotter(images,nToStack,config):
  Nz = images.shape[2]
  for i in range(0,Nz - nToStack + 1):
    stacked = np.sum(images[:, :, i:i+nToStack], axis=2)
    plotImage(stacked.T,config,log_scale=True,vmin=1*nToStack,vmax=config.camera_well_depth*nToStack)
