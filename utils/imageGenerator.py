import numpy as np

def makeMesoSPIMImages(tracks, config):
  Nx, Ny, Nz = config.image_size_pixels[0], config.image_size_pixels[1], config.num_slices_z
  xmin_um = -(Nx/2. * config.pixel_size_um)
  ymin_um = -(Ny/2. * config.pixel_size_um)
  zmin_um = -(Nz/2. * config.slice_depth_um)

  # Make fudge factor lookup
  fudge_factors = {sim.pdg_code: sim.cc_per_vacancy for sim in config.Trim_sims}

  images = np.zeros((Nx, Ny, Nz), dtype=np.float32)

  #TODO: can probably multithread this
  for track in tracks:
    # Apply fudge factor
    ff = fudge_factors.get(track.pdg_code, 1.0)
    vals = track.track_nVacancies * 1

    ix = ((track.track_xs_nm / 1000 - xmin_um) / config.pixel_size_um).astype(int)
    iy = ((track.track_ys_nm / 1000 - ymin_um) / config.pixel_size_um).astype(int)
    iz = ((track.track_zs_nm / 1000 - zmin_um) / config.slice_depth_um).astype(int)

    np.add.at(images, (ix, iy, iz), vals)
  #PSF

  #Generate noise mask

  #return camera images -- we will handle plotting in a separate step
  return images
