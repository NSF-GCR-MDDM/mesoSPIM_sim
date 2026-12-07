import math
import numpy as np
import h5py
from numba import njit

#Analytic PSF: each vacancy adds nVacs times its axial response at this frame's focal plane, times the fraction of its lateral Gaussian inside each pixel
#Only pixels within n_sigma*sigma_xy_nm of the vacancy are filled.
#Vacancy coordinates are relative to the FOV corner, so pixel ix covers [ix*pixel_size_nm,(ix+1)*pixel_size_nm)
@njit
def apply_analytic_psf(xs, ys, zs, nVacs, Nx, Ny, pixel_size_nm, z_frame_nm, sigma_xy_nm, sigma_z_nm, n_sigma):
  image = np.zeros((Ny, Nx), dtype=np.float32)
  sqrt2_sigma_xy = math.sqrt(2.)*sigma_xy_nm
  reach_nm = n_sigma*sigma_xy_nm

  for i in range(xs.shape[0]):
    #Axial response of this frame: measured Gaussian centered on the frame's focal plane, 1 for a vacancy in focus
    dz = zs[i] - z_frame_nm
    if abs(dz) > n_sigma*sigma_z_nm:
      continue
    fz = math.exp(-dz*dz/(2.*sigma_z_nm*sigma_z_nm))

    #Pixels within n_sigma of the vacancy, clipped to the image
    ix0 = max(int(math.floor((xs[i] - reach_nm)/pixel_size_nm)), 0)
    ix1 = min(int(math.floor((xs[i] + reach_nm)/pixel_size_nm)), Nx-1)
    iy0 = max(int(math.floor((ys[i] - reach_nm)/pixel_size_nm)), 0)
    iy1 = min(int(math.floor((ys[i] + reach_nm)/pixel_size_nm)), Ny-1)
    if ix0 > ix1 or iy0 > iy1:
      continue

    #Fraction inside each pixel column, computed once per vacancy
    fxs = np.empty(ix1 - ix0 + 1)
    for ix in range(ix0, ix1+1):
      fxs[ix-ix0] = 0.5*(math.erf(((ix+1)*pixel_size_nm - xs[i])/sqrt2_sigma_xy) - math.erf((ix*pixel_size_nm - xs[i])/sqrt2_sigma_xy))

    for iy in range(iy0, iy1+1):
      fy = 0.5*(math.erf(((iy+1)*pixel_size_nm - ys[i])/sqrt2_sigma_xy) - math.erf((iy*pixel_size_nm - ys[i])/sqrt2_sigma_xy))
      w = nVacs[i]*fz*fy
      for ix in range(ix0, ix1+1):
        image[iy, ix] += w*fxs[ix-ix0]

  return image

#Make the stack of mesoSPIM frames from the flat vacancy arrays returned by getTracks. Returns (num_slices_z, Ny, Nx)
#Frame f is focused at z = (f+0.5)*slice_depth, starting at the FOV corner. Only vacancies flagged in_bounds are used
def generateMesoSPIMImages(vacancies,config,n_sigma=4.):
  mesoSPIM_params = config["mesoSPIM_params"]
  Ny, Nx = mesoSPIM_params["image_size_pixels"]
  pixel_size_nm = mesoSPIM_params["pixel_size_um"]/mesoSPIM_params["magnification"]*1000.
  slice_depth_nm = mesoSPIM_params["slice_depth_um"]*1000.
  sigma_xy_nm = mesoSPIM_params["psf_sigma_xy_nm"]
  sigma_z_nm = mesoSPIM_params["psf_sigma_z_nm"]
  nFrames = mesoSPIM_params["num_slices_z"]

  #Vacancies within the FOV plus the PSF margin. getTracks sorts by z, and masking keeps that order
  in_bounds = vacancies["in_bounds"]
  xs = vacancies["xs_nm"][in_bounds]
  ys = vacancies["ys_nm"][in_bounds]
  zs = vacancies["zs_nm"][in_bounds]
  nVacs = vacancies["nVacs"][in_bounds]

  images = np.zeros((nFrames, Ny, Nx), dtype=np.float32)
  for f in range(nFrames):
    z_frame_nm = (f + 0.5)*slice_depth_nm

    if mesoSPIM_params["enable_psf_blur"]:
      #Only vacancies within n_sigma of the focal plane can contribute. z is sorted, so this is a slice
      lo = np.searchsorted(zs, z_frame_nm - n_sigma*sigma_z_nm, side="left")
      hi = np.searchsorted(zs, z_frame_nm + n_sigma*sigma_z_nm, side="right")
      images[f] = apply_analytic_psf(xs[lo:hi], ys[lo:hi], zs[lo:hi], nVacs[lo:hi], Nx, Ny, pixel_size_nm,
                                     z_frame_nm, sigma_xy_nm, sigma_z_nm, n_sigma)
    else:
      #No PSF: each vacancy goes into the pixel it sits in, in the frame whose step it falls in
      lo = np.searchsorted(zs, f*slice_depth_nm, side="left")
      hi = np.searchsorted(zs, (f + 1)*slice_depth_nm, side="left")
      images[f], _, _ = np.histogram2d(ys[lo:hi], xs[lo:hi], bins=[Ny, Nx],
                                       range=[[0., Ny*pixel_size_nm], [0., Nx*pixel_size_nm]], weights=nVacs[lo:hi])

  #Vacancies to detected counts
  images *= mesoSPIM_params["detected_photons_per_CC"]

  #Add noise if requested
  if mesoSPIM_params["enable_readout_noise"]:
    images += np.random.normal(loc=0.0, scale=mesoSPIM_params["readout_noise"], size=images.shape)

  if mesoSPIM_params["enable_dark_current"]:
    images += np.random.poisson(lam=mesoSPIM_params["dark_current"]*mesoSPIM_params["exposure_time_sec"], size=images.shape)

  return images

#Write the frame stack in the same layout as mesoSPIM data files, so main_analysis.py can read it:
#"data" is (nFrames, Ny, Nx), and the "image_metadata" group has one entry per frame in each dataset.
#Only the metadata the analysis uses is written: image center x, y, z (um), pixel sizes (um) and zoom
def writeMesoSPIMImages(images,config,filename):
  mesoSPIM_params = config["mesoSPIM_params"]
  nFrames, Ny, Nx = images.shape
  pixel_size_um = mesoSPIM_params["pixel_size_um"]/mesoSPIM_params["magnification"]
  slice_depth_um = mesoSPIM_params["slice_depth_um"]

  #Camera counts: round, clip to the camera's range, and store as unsigned 16-bit like real frames
  data = np.clip(np.rint(images), 0, mesoSPIM_params["pixel_bit_depth"]).astype(np.uint16)

  #Every frame shares the FOV center in x and y. Frame f is focused at z = (f+0.5)*slice_depth, as in generateMesoSPIMImages
  frame_xs_um = np.full(nFrames, Nx*pixel_size_um/2.)
  frame_ys_um = np.full(nFrames, Ny*pixel_size_um/2.)
  frame_zs_um = (np.arange(nFrames) + 0.5)*slice_depth_um

  with h5py.File(filename, "w") as f:
    f.create_dataset("data", data=data)
    metadata = f.create_group("image_metadata")
    metadata.create_dataset("x", data=frame_xs_um)
    metadata.create_dataset("y", data=frame_ys_um)
    metadata.create_dataset("z", data=frame_zs_um)
    metadata.create_dataset("pixelsize_x", data=np.full(nFrames, pixel_size_um))
    metadata.create_dataset("pixelsize_y", data=np.full(nFrames, pixel_size_um))
    metadata.create_dataset("zoom", data=np.array([mesoSPIM_params["lens"]]*nFrames, dtype=h5py.string_dtype()))
  print(f"Wrote {nFrames} frames to {filename}")
