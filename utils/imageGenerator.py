import numpy as np
import math
import multiprocessing as mp
from tqdm import tqdm
from numba import njit, prange

@njit(parallel=True)
def voxelize_points(xs,ys,Nx,Ny,pixel_size):
  image = np.zeros((Nx,Ny), dtype=np.float32)
  for i in prange(xs.shape[0]):
    ix = int(xs[i] / pixel_size)
    iy = int(ys[i] / pixel_size)

    image[ix, iy] += 1
  return image 

#Takes flat arrays of image points (or candidate). Applyies gaussian smearing
def apply_psf(xs, ys, zs, nVacancies, sigma_xy, sigma_z):
  n = len(xs)
  if n == 0:
    return np.array([]), np.array([]), np.array([])

  #Poisson sampling of # of detected photons
  nVacancies = np.random.poisson(nVacancies)

  #Now repeat the x,y,z sites based on the number of sampled photons
  xs_rep = np.repeat(xs, nVacancies.astype(np.int32))
  ys_rep = np.repeat(ys, nVacancies.astype(np.int32))
  zs_rep = np.repeat(zs, nVacancies.astype(np.int32))

  # Add random noise directly to repeated array to model the PSF blurring
  xs_smeared = xs_rep + np.random.normal(0.0, sigma_xy, size=xs_rep.shape)
  ys_smeared = ys_rep + np.random.normal(0.0, sigma_xy, size=ys_rep.shape)
  zs_smeared = zs_rep + np.random.normal(0.0, sigma_z, size=zs_rep.shape)

  return xs_smeared, ys_smeared, zs_smeared

################################
#MULTITHREADED IMAGE GENERATOR##
################################
def image_processor(theta):
  Nx,Ny,Nz=theta[0],theta[1],theta[2]
  effective_pixel_size_um = theta[3]
  buffer_xy_nm,buffer_z_nm = theta[4],theta[5]
  sliceNum = theta[6]
  slice_depth_um = theta[7]
  all_xs,all_ys,all_zs = theta[8],theta[9],theta[10]
  all_nVacancies = theta[11]
  enable_psf_blur = theta[12]
  sigma_xy_nm,sigma_z_nm = theta[13],theta[14]
  enable_readout_noise, readout_noise = theta[15], theta[16]
  enable_dark_current,dark_current,exposure_time_sec = theta[17],theta[18],theta[19]
  camera_well_depth = theta[20]

  #Get bounds
  # TODO we eventually might want to make non-centered slices
  image_xbounds_nm = [-Nx*effective_pixel_size_um*1000./2., Nx*effective_pixel_size_um*1000./2.]
  image_ybounds_nm = [-Ny*effective_pixel_size_um*1000./2., Ny*effective_pixel_size_um*1000./2.]
  start_z_nm = -Nz*slice_depth_um*1000./2. + sliceNum * slice_depth_um*1000
  image_zbounds_nm = [start_z_nm,start_z_nm + slice_depth_um*1000.]

  images_bounds_nm = [image_xbounds_nm[0],image_xbounds_nm[1],
                      image_ybounds_nm[0],image_ybounds_nm[1],
                      image_zbounds_nm[0],image_zbounds_nm[1]]

  #Get valid indices
  mask = ((all_xs >= image_xbounds_nm[0] - buffer_xy_nm) & (all_xs < image_xbounds_nm[1] + buffer_xy_nm) &
          (all_ys >= image_ybounds_nm[0] - buffer_xy_nm) & (all_ys < image_ybounds_nm[1] + buffer_xy_nm)  &
          (all_zs >= image_zbounds_nm[0] - buffer_z_nm) & (all_zs < image_zbounds_nm[1] + buffer_z_nm))
  
  xs_nm = all_xs[mask]
  ys_nm = all_ys[mask]
  zs_nm = all_zs[mask]
  nVacancies = all_nVacancies[mask]

  #Apply PSF
  if enable_psf_blur==True:
    smeared_xs_nm,smeared_ys_nm,smeared_zs_nm = apply_psf(xs_nm,ys_nm,zs_nm,nVacancies,sigma_xy_nm,sigma_z_nm)

    #Clip to image
    mask = ((smeared_xs_nm >= image_xbounds_nm[0]) & (smeared_xs_nm < image_xbounds_nm[1]) &
            (smeared_ys_nm >= image_ybounds_nm[0]) & (smeared_ys_nm < image_ybounds_nm[1])  &
            (smeared_zs_nm >= image_zbounds_nm[0]) & (smeared_zs_nm < image_zbounds_nm[1]))
    xs_nm = smeared_xs_nm[mask]
    ys_nm = smeared_ys_nm[mask]
    zs_nm = smeared_zs_nm[mask]
  else:
    # Replicate each point by its corresponding number of vacancies
    xs_nm = np.repeat(xs_nm, nVacancies.astype(np.int32))
    ys_nm = np.repeat(ys_nm, nVacancies.astype(np.int32))
    zs_nm = np.repeat(zs_nm, nVacancies.astype(np.int32))

  #Subtract off offset -- only one z index the way we have this set up now
  xs_nm = xs_nm - image_xbounds_nm[0]
  ys_nm = ys_nm - image_ybounds_nm[0]

  #Voxelize
  image = voxelize_points(xs_nm,ys_nm,Nx,Ny,effective_pixel_size_um*1000)

  #Apply noise
  if enable_readout_noise == True:
    image += np.random.normal(loc=0.0, scale=readout_noise, size=image.shape)

  if enable_dark_current == True:
    image += np.random.poisson(lam=dark_current*exposure_time_sec, size=image.shape)
  
  image = np.clip(image, a_min=0, a_max=camera_well_depth)

  return image,images_bounds_nm

#################
##MAIN FUNCTION##
#################
def makeMesoSPIMImages(tracks, config):
  #Calculate effective pixel size
  effective_pixel_size_um = config.pixel_size_um / config.magnification
  Nx = config.image_size_pixels[0]
  Ny = config.image_size_pixels[1]
  Nz = config.num_slices_z

  #Calculate PSF sigma
  if config.enable_psf_blur==True:
    #"Realisation of a Digitally Scanned Laser Light Sheet Fluorescence Microscope (DSLM) with determination of System Resolution"
    #James Anthony Seyforth, King's College, 2016
    #Equations 18 and 19
    if config.psf_sigma_xy_nm == 0:
      sigma_xy_nm = 0.21 * config.emission_wavelength_nm / config.NA_det
    else:
      sigma_xy_nm = config.psf_sigma_xy_nm 

    if config.psf_sigma_z_nm == 0:
      t1 = math.pow(config.NA_ill/(0.21 * config.excitation_wavelength_nm),2)
      theta_det = math.asin(config.NA_det/config.n_det)
      t2 = math.pow(config.n_det * (1 - math.cos(theta_det)) / (0.34 * config.emission_wavelength_nm),2)
      sigma_z_nm = 1/math.sqrt(t1 + t2)
    else:
      sigma_z_nm = config.psf_sigma_z_nm

    print("Sigma_xy is {0:.2f} nm".format(sigma_xy_nm))
    print("Sigma_z is {0:.2f} nm".format(sigma_z_nm))
  else:
    sigma_xy_nm = 0
    sigma_z_nm = 0

  #Flatten arrays
  all_xs = np.concatenate([t.track_xs_nm for t in tracks])
  all_ys = np.concatenate([t.track_ys_nm for t in tracks])
  all_zs = np.concatenate([t.track_zs_nm for t in tracks])
  all_nVacancies = np.concatenate([t.track_nVacancies for t in tracks])
  all_trackIDs   = np.concatenate([np.full(len(t.track_xs_nm), t.trackID) for t in tracks])
  all_pdgCodes   = np.concatenate([np.full(len(t.track_xs_nm), t.pdgCode) for t in tracks])

  #Get PDG-dependent fudge factors
  detected_photons_per_CC_per_pdg = {}
  for trimInfo in config.TrimSimInfos:
    detected_photons_per_CC_per_pdg[str(trimInfo.pdgCode)] = trimInfo.cc_per_vacancy*config.detected_photons_per_CC

  #Scale nVacancies appropriately
  scaleFactors = np.asarray([detected_photons_per_CC_per_pdg[str(i)] for i in all_pdgCodes])
  all_nVacancies = all_nVacancies * scaleFactors


  #Calculate "buffer zone" to potentially process tracks that bleed into our image from outside of it via PSF
  if config.enable_psf_blur:
    #Only voxelize/PSF region close to image
    nSigma = 4
    buffer_xy_nm = nSigma * sigma_xy_nm
    buffer_z_nm = nSigma * sigma_z_nm
  else:
    buffer_xy_nm = 0
    buffer_z_nm = 0

  #Slice-by-slice processing
  print("Generating images...")
  
  #TQDM ordered imap call 
  items = [(Nx,Ny,Nz,
            effective_pixel_size_um,
            buffer_xy_nm,buffer_z_nm,
            i,
            config.slice_depth_um,
            all_xs,all_ys,all_zs,all_nVacancies,
            config.enable_psf_blur,
            sigma_xy_nm,sigma_z_nm,
            config.enable_readout_noise, config.readout_noise,
            config.enable_dark_current,config.dark_current,config.exposure_time_sec,
            config.camera_well_depth) for i in range(Nz)]
  
  with mp.Pool(config.nThreads) as pool:
    results = list(tqdm(pool.imap(image_processor, items), total=Nz))

  images = [r[0] for r in results]
  image_bounds_nm = np.array([r[1] for r in results])
  images = np.stack(images,axis=2)
  

  return images,image_bounds_nm