import numpy as np
from numba import njit, prange

@njit(parallel=True)
def apply_psf_and_voxelize(xs, ys, zs, nVacs, Nx, Ny, pixel_size,
                 xmin_nm, ymin_nm, zmin_nm, zmax_nm,
                 enable_psf, sigma_xy_nm, sigma_z_nm, R=20):

  image = np.zeros((Ny, Nx), dtype=np.float32)

  for i in prange(xs.shape[0]):

    if enable_psf:
      w = nVacs[i] / R
      for r in range(R):
        x = xs[i] + np.random.normal(0.0, sigma_xy_nm)
        y = ys[i] + np.random.normal(0.0, sigma_xy_nm)
        z = zs[i] + np.random.normal(0.0, sigma_z_nm)

        if z < zmin_nm or z >= zmax_nm:
          continue

        ix = int((x - xmin_nm) / pixel_size)
        iy = int((y - ymin_nm) / pixel_size)

        if 0 <= ix < Nx and 0 <= iy < Ny:
          image[iy, ix] += w

    else:
      # no PSF: just voxelize once
      if zs[i] < zmin_nm or zs[i] >= zmax_nm:
        continue

      ix = int((xs[i] - xmin_nm) / pixel_size)
      iy = int((ys[i] - ymin_nm) / pixel_size)

      if 0 <= ix < Nx and 0 <= iy < Ny:
        image[iy, ix] += nVacs[i]

  return image


def generateMesoSPIMImage(recoils,bounds,config,buffer_um=10):
  #Step through tracks. Step through vacancy clouds, mask so we only contain vacancies within bounds + buffer. Note that vacancy positions in tracks are in nm
  all_xs, all_ys, all_zs, all_vacs = [], [], [], []

  for r in recoils:
    for t in r.tracks:
      all_xs.append(t.xs_nm)
      all_ys.append(t.ys_nm)
      all_zs.append(t.zs_nm)
      all_vacs.append(t.nVacs)

  #make flat lists for rapid processing
  xs_nm = np.concatenate(all_xs)
  ys_nm = np.concatenate(all_ys)
  zs_nm = np.concatenate(all_zs)
  nVacs = np.concatenate(all_vacs)

  #Clip to points within buffer--convert bounds to nm. Only these bounds can show up in our image
  buffer_nm = buffer_um*1000
  bounds_nm = [i*1000 for i in bounds] #Now in nm
  bounds_nm_with_buffer = [b for b in bounds_nm]
  bounds_nm_with_buffer[0] = bounds_nm_with_buffer[0] - buffer_nm
  bounds_nm_with_buffer[1] = bounds_nm_with_buffer[1] + buffer_nm
  bounds_nm_with_buffer[2] = bounds_nm_with_buffer[2] - buffer_nm
  bounds_nm_with_buffer[3] = bounds_nm_with_buffer[3] + buffer_nm
  bounds_nm_with_buffer[4] = bounds_nm_with_buffer[4] - buffer_nm
  bounds_nm_with_buffer[5] = bounds_nm_with_buffer[5] + buffer_nm

  mask = (xs_nm >= bounds_nm_with_buffer[0]) & (xs_nm < bounds_nm_with_buffer[1]) & \
         (ys_nm >= bounds_nm_with_buffer[2]) & (ys_nm < bounds_nm_with_buffer[3]) & \
         (zs_nm >= bounds_nm_with_buffer[4]) & (zs_nm < bounds_nm_with_buffer[5])
  xs_nm = xs_nm[mask]
  ys_nm = ys_nm[mask]
  zs_nm = zs_nm[mask]
  nVacs = nVacs[mask]

  #Apply PSF
  sigma_xy_nm = config["mesoSPIM_params"]["psf_sigma_xy_nm"]
  sigma_z_nm = config["mesoSPIM_params"]["psf_sigma_z_nm"]
  Ny, Nx = config["mesoSPIM_params"]["image_size_pixels"]
  mag = config["mesoSPIM_params"]["magnification"]
  pixel_size_nm = (config["mesoSPIM_params"]["pixel_size_um"] / mag) * 1000

  image = apply_psf_and_voxelize(
    xs_nm, ys_nm, zs_nm, nVacs,
    Nx, Ny,
    pixel_size_nm,
    bounds_nm[0], bounds_nm[2], #xmin, ymin
    bounds_nm[4], bounds_nm[5], #zmin, zmax
    config["mesoSPIM_params"]["enable_psf_blur"],
    sigma_xy_nm,
    sigma_z_nm
  )

  image *= config["mesoSPIM_params"]["detected_photons_per_CC"]


  #Add noise if requested
  if config["mesoSPIM_params"]["enable_readout_noise"]:
    image += np.random.normal(loc=0.0, scale=config["mesoSPIM_params"]["readout_noise"], size=image.shape)

  if config["mesoSPIM_params"]["enable_dark_current"]:
    image += np.random.poisson(lam=config["mesoSPIM_params"]["dark_current"]*config["mesoSPIM_params"]["exposure_time_sec"], size=image.shape)

  return image