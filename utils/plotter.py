import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch
from matplotlib.patches import FancyArrowPatch

def plotImage(image,image_bounds_nm,config,tracks,vmin=0.5,vmax=10000,logy=False):

  #Determining canvas window size somewhat arbitrarily
  max_x = 7.
  scale_factor = max_x/config.image_size_pixels[0]
  x_size = config.image_size_pixels[0]*scale_factor
  y_size = config.image_size_pixels[1]*scale_factor

  #Make canvas
  fig,ax = plt.subplots(figsize=(x_size,y_size))
  plt.subplots_adjust(right=0.85)  # leave room for colorbar + legend
  ax.set_xlabel("x ("+chr(181)+"m)")
  ax.set_ylabel("y ("+chr(181)+"m)")
  
  #If we're plotting the color map
  if config.show_colormap == True:
    cmap = cm.get_cmap(config.colormap_name).copy()
    if config.colormap_name == "viridis":
      cmap.set_under("white")
    elif config.colormap_name =="afmhot":
      cmap.set_under("black")
    else:
      cmap.set_under("white")

    image = image.T

    height_px, width_px = image.shape
    effective_pixel_size = config.pixel_size_um / config.magnification
    extent = [0, width_px * effective_pixel_size, 0, height_px * effective_pixel_size]

    if logy:
        image = np.where(image <= 0, 1e-10, image)
        im = ax.imshow(image, norm=LogNorm(vmin=vmin, vmax=vmax),
                      cmap=cmap, origin="lower", interpolation='none', extent=extent)
    else:
        im = ax.imshow(image, vmin=vmin, vmax=vmax,
                      cmap=cmap, origin="lower", interpolation='none', extent=extent)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

  if not config.plot_vectors=="None":
    #Make flat lists of points, track IDs, PDGCodes
    all_xs = np.concatenate([t.track_xs_nm for t in tracks])
    all_ys = np.concatenate([t.track_ys_nm for t in tracks])
    all_zs = np.concatenate([t.track_zs_nm for t in tracks])
    all_trackIDs   = np.concatenate([np.full(len(t.track_xs_nm), t.trackID) for t in tracks])
    all_pdgCodes   = np.concatenate([np.full(len(t.track_xs_nm), t.pdgCode) for t in tracks])
    all_origin_xs = np.concatenate([np.full(len(t.track_xs_nm), t.origin_x_nm) for t in tracks])
    all_origin_ys = np.concatenate([np.full(len(t.track_xs_nm), t.origin_y_nm) for t in tracks])
    all_origin_zs = np.concatenate([np.full(len(t.track_xs_nm), t.origin_z_nm) for t in tracks])

    #Keep colors consistent
    codes = np.array(all_pdgCodes)
    unique_codes = np.unique(codes)
    color_map = {code: cm.tab20(i % 20) for i, code in enumerate(unique_codes)}
    colors = [color_map[code] for code in codes]

    #Get tracks in the passed in slice
    image_bounds_mask = ((all_xs >= image_bounds_nm[0]) & (all_xs < image_bounds_nm[1]) &
                         (all_ys >= image_bounds_nm[2]) & (all_ys < image_bounds_nm[3]) &
                         (all_zs >= image_bounds_nm[4]) & (all_zs < image_bounds_nm[5]))
    xs_nm = all_xs[image_bounds_mask]
    ys_nm = all_ys[image_bounds_mask]
    zs_nm = all_zs[image_bounds_mask]
    origin_xs_nm = all_origin_xs[image_bounds_mask]
    origin_ys_nm = all_origin_ys[image_bounds_mask]
    origin_zs_nm = all_origin_zs[image_bounds_mask]
    trackIDs = all_trackIDs[image_bounds_mask]
    pdgCodes = all_pdgCodes[image_bounds_mask]
    unique_trackIDs = np.unique(trackIDs)

    #Step through tracks
    for trackID in unique_trackIDs:
      track_mask = (trackIDs == trackID)
      track_xs_nm = xs_nm[track_mask] - image_bounds_nm[0]
      track_ys_nm = ys_nm[track_mask] - image_bounds_nm[2]
      track_origin_xs_nm = origin_xs_nm[track_mask] - image_bounds_nm[0]
      track_origin_ys_nm = origin_ys_nm[track_mask] - image_bounds_nm[2]
      track_pdgCode = pdgCodes[track_mask][0]

      xstart_um = track_origin_xs_nm[0]/1000.
      xend_um =track_xs_nm[-1]/1000.
      ystart_um = track_origin_ys_nm[0]/1000.
      yend_um = track_ys_nm[-1]/1000.

      dx = xend_um - xstart_um
      dy = yend_um - ystart_um

      if config.plot_vectors == "PDGCode":
        color = color_map[track_pdgCode]

        # Create arrow manually with fixed head size
        arrow = FancyArrowPatch(
          posA=(xstart_um, ystart_um),
          posB=(xstart_um + dx, ystart_um + dy),
          arrowstyle='-|>',
          mutation_scale=7,      # HEAD SIZE (increase to make bigger)
          color=color,
          linewidth=1.0,
          alpha=0.6
        )
        ax.add_patch(arrow)

        
      elif config.plot_vectors=="Sim":
        print("TODO")

    if config.plot_vectors=="PDGCode":

      legend_elements = [
          Patch(facecolor=color_map[code], label=str(code))
          for code in unique_codes
      ]
      ax.legend(
        handles=legend_elements,
        title="PDG Code",
        loc="center left",
        bbox_to_anchor=(1.35, 0.5),
        borderaxespad=0.,
        fontsize='small'
      )
  
  plt.tight_layout()  # Optional, if you're not using it already
  plt.show()


#For debugging, plots tracks via scatter
def plotTracks(trackInfo):
  
  colors = ["tab:blue","tab:orange","tab:green","tab:red","tab:purple",
            "tab:brown","tab:pink","tab:gray","tab:olive","tab:cyan"]
  
  pdgCodes = []
  for track in trackInfo:
     if not track.pdgCode in pdgCodes:
        pdgCodes.append(track.pdgCode)
  
  if len(pdgCodes)>10:
     pdgCodes = pdgCodes[0:10]

  #Plot 2D projection of all tracks. Color by PDG code
  fig,ax = plt.subplots()

  itrack=0
  maxTracks=10000
  for itrack,track in enumerate(trackInfo):
    if itrack%100==0:
      print(f"On track {itrack} of {len(trackInfo)}")
    if track.pdgCode in pdgCodes:
      idx = pdgCodes.index(track.pdgCode)
      ax.scatter(track.track_xs_nm,track.track_ys_nm,color=colors[idx])
      itrack+=1
      if itrack>maxTracks:
         break
  plt.show()