import numpy as np
import math
from scipy.ndimage import gaussian_filter

#Takes a track and applies PSF smearing to x,y,z positions
def splat_gaussian(xs,ys,zs,
                   sigma_xy,sigma_z,overSampling=10):
  new_xs = []
  new_ys = []
  new_zs = []
  
  for i in range(0,len(xs)):
    nPhotons = overSampling
    dx = np.random.normal(loc=0.0, scale=sigma_xy, size=nPhotons)
    dy = np.random.normal(loc=0.0, scale=sigma_xy, size=nPhotons)
    dz = np.random.normal(loc=0.0, scale=sigma_z, size=nPhotons)
    new_xs.extend(xs[i]+dx)
    new_ys.extend(ys[i]+dy)
    new_zs.extend(zs[i]+dz)        

  return np.array(new_xs),np.array(new_ys),np.array(new_zs)

def makeMesoSPIMImages(tracks, config):
  #Calculate effective pixel size
  effective_pixel_size_um = config.pixel_size_um / config.magnification
  Nx = config.image_size_pixels[0]
  Ny = config.image_size_pixels[1]
  Nz = config.num_slices_z
  
  xmin_um = -(Nx/2. * effective_pixel_size_um)
  xmax_um = (Nx/2.) * effective_pixel_size_um
  ymin_um = -(Ny/2. * effective_pixel_size_um)
  ymax_um = (Ny/2.) * effective_pixel_size_um
  zmin_um = -(Nz/2. * config.slice_depth_um)
  zmax_um = Nz/2. * config.slice_depth_um

  # Make fudge factor lookup
  fudge_factors = {sim.pdg_code: sim.cc_per_vacancy for sim in config.Trim_sims}

  images = np.zeros((Nx, Ny, Nz), dtype=np.float32)

  #PSF
  if config.enable_psf_blur==True:
    #"Realisation of a Digitally Scanned Laser Light Sheet Fluorescence Microscope (DSLM) with determination of System Resolution"
    #James Anthony Seyforth, King's College, 2016
    #Equations 18 and 19
    sigma_xy_nm = 0.21 * config.emission_wavelength_nm / config.NA_det
    t1 = math.pow(config.NA_ill/(0.21 * config.excitation_wavelength_nm),2)
    theta_det = math.asin(config.NA_det/config.n_det)
    t2 = math.pow(config.n_det * (1 - math.cos(theta_det)) / (0.34 * config.emission_wavelength_nm),2)
    sigma_z_nm = 1/math.sqrt(t1 + t2)
    print(f"Sigma_xy is {sigma_xy_nm} nm")
    print(f"Sigma_z is {sigma_z_nm} nm")

    nSigma = 4
    buffer_xy_um = nSigma * sigma_xy_nm / 1000
    buffer_z_um = nSigma * sigma_z_nm / 1000

  #TODO: Multithread this
  for track in tracks:
    # Apply fudge factor
    ff = fudge_factors.get(track.pdg_code, 1.0) #TODO

    #Apply PSF
    if config.enable_psf_blur == True:
      #Only voxelize/PSF region close to image
      x_vox_min = xmin_um - buffer_xy_um
      x_vox_max = xmax_um + buffer_xy_um
      y_vox_min = ymin_um - buffer_xy_um
      y_vox_max = ymax_um + buffer_xy_um
      z_vox_min = zmin_um - buffer_z_um
      z_vox_max = zmax_um + buffer_z_um

      xs_nm = track.track_xs_nm
      ys_nm = track.track_ys_nm
      zs_nm = track.track_zs_nm

      mask = ((xs_nm / 1000 >= x_vox_min) & (xs_nm / 1000 <= x_vox_max) &
              (ys_nm / 1000 >= y_vox_min) & (ys_nm / 1000 <= y_vox_max) &
              (zs_nm / 1000 >= z_vox_min) & (zs_nm / 1000 <= z_vox_max))
      xs_nm = xs_nm[mask]
      ys_nm = ys_nm[mask]
      zs_nm = zs_nm[mask]

      if not np.any(mask):
        continue

      xs_nm,ys_nm,zs_nm = splat_gaussian(xs_nm,ys_nm,zs_nm,
                                         sigma_xy_nm,sigma_z_nm)
      ix = ((xs_nm / 1000 - xmin_um) / effective_pixel_size_um).astype(int)
      iy = ((ys_nm / 1000 - ymin_um) / effective_pixel_size_um).astype(int)
      iz = ((zs_nm / 1000 - zmin_um) / config.slice_depth_um).astype(int)
      
    else:
      xs_nm = track.track_xs_nm
      ys_nm = track.track_ys_nm
      zs_nm = track.track_zs_nm
      mask = ((xs_nm / 1000 >= xmin_um) & (xs_nm / 1000 <= xmax_um) &
              (ys_nm / 1000 >= ymin_um) & (ys_nm / 1000 <= ymax_um) &
              (zs_nm / 1000 >= zmin_um) & (zs_nm / 1000 <= zmax_um))
      xs_nm = xs_nm[mask]
      ys_nm = ys_nm[mask]
      zs_nm = zs_nm[mask]

      if not np.any(mask):
        continue
      
      ix = ((xs_nm / 1000 - xmin_um) / effective_pixel_size_um).astype(int)
      iy = ((ys_nm / 1000 - ymin_um) / effective_pixel_size_um).astype(int)
      iz = ((zs_nm / 1000 - zmin_um) / config.slice_depth_um).astype(int)

    # Build a mask for valid voxel indices
    valid = (
      (ix >= 0) & (ix < Nx) &
      (iy >= 0) & (iy < Ny) &
      (iz >= 0) & (iz < Nz)
    )

    # Apply the mask to all arrays
    ix = ix[valid]
    iy = iy[valid]
    iz = iz[valid]

    np.add.at(images, (ix, iy, iz), 1.0)

  #Generate noise mask

  #return camera images -- we will handle plotting in a separate step
  return images
