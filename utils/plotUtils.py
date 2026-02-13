import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch
from matplotlib.patches import FancyArrowPatch

def plotImage(image, bounds_um, config, recoils=None, vmin=0.5, vmax=10000, logz=True):
    Ny,Nx = image.shape

    fig, ax = plt.subplots()
    
    bounds_nm = [i*1000 for i in bounds_um]
    
    # Calculate pixel size for track overlay
    mag = config["mesoSPIM_params"]["magnification"]
    pixel_size_nm = (config["mesoSPIM_params"]["pixel_size_um"] / mag) * 1000

    cmap_name = config.get("colormap_name", "viridis")
    cmap = cm.get_cmap(cmap_name).copy()
    cmap.set_under("black" if cmap_name == "afmhot" else "white")
    
    if logz:
        # vmin/vmax are baked into the norm here
        norm = LogNorm(vmin=vmin, vmax=vmax)
        v_min_pass, v_max_pass = None, None
    else:
        norm = None
        v_min_pass, v_max_pass = vmin, vmax

    # Plotting without extent - axes will be 0 to Nx, 0 to Ny
    im = ax.imshow(image, cmap=cmap, norm=norm, origin='lower', extent=[0,2304,0,4096],
                   interpolation='none', vmin=v_min_pass, vmax=v_max_pass) 
    
    fig.colorbar(im, ax=ax, label="Counts", fraction=0.04, pad=0.02)
    # Fast Scatter Overlay
    if recoils is not None:
        all_px = []
        all_py = []
        for r in recoils:
            for t in r.tracks:
                z_mask = (t.zs_nm >= bounds_nm[4]) & (t.zs_nm < bounds_nm[5])
                if not np.any(z_mask):
                    continue

                # 2. Convert to pixel indices
                px = (t.xs_nm[z_mask] - bounds_nm[0]) / pixel_size_nm
                py = (t.ys_nm[z_mask] - bounds_nm[2]) / pixel_size_nm
                
                # 3. XY-filter
                m = (px >= 0) & (px < Nx) & (py >= 0) & (py < Ny)
                if np.any(m):
                    all_px.append(px[m])
                    all_py.append(py[m])
        if all_px:
            # Flatten everything into two large arrays
            concat_px = np.concatenate(all_px)
            print(len(concat_px))
            concat_py = np.concatenate(all_py)
            # 4. Safety Cap: If you have millions of points, scatter will still die.
            # Subsample for the visual overlay if count is > 50,000
            if len(concat_px) > 50000:
                idx = np.random.choice(len(concat_px), 50000, replace=False)
                concat_px = concat_px[idx]
                concat_py = concat_py[idx]

            print(f"Overlaying {len(concat_px)} points.")
            # zorder=10 ensures it sits ON TOP of the image
            ax.scatter(concat_px, concat_py, s=0.5, color='red', alpha=0.6, edgecolors='none', zorder=10)
    #ax.set_aspect('auto')
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    ax.set_xlim(0,2304)
    ax.set_ylim(0,4096) 
    plt.show()