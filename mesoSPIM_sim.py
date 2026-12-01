import sys
import os
os.environ["OMP_NUM_THREADS"] = '1'
import multiprocessing as mp
import numpy as np
import h5py
from utils import configLoader, recoilGenerator, trimTrackAssigner, trackGenerator, imageGenerator, plotUtils

if __name__ == "__main__":
  #mp.set_start_method("spawn", force=True)

  #Pass in config file - all this does is check input is valid
  configFilename = sys.argv[1]
  config = configLoader.loadConfig(configFilename)
  print("Loaded config!")

  #Get list of tracks to generate
  recoils = []
  #Deal with radiogenic recoils
  if "radiogenic_sources" in config:
    for isotope in config["radiogenic_sources"]["isotopes"].keys():
      radiogenic_recoils = recoilGenerator.getRadiogenicRecoils(isotope,config)
      recoils.extend(radiogenic_recoils)

  #TODO deal with external sources

  #Assign unique TRIM track indices to each recoil track
  trimTrackAssigner.getTrimTrackIDs(recoils,config)

  #TODO: If we wanted here we could make some 1D hists of recoil spectra here

  #Given the number of Z slices, we need to generate image coords to plug into a multithreaded call. 
  #The approach we'll take for now is assuming these images are centered in x,y, and start at one Z edge of the crystal. 
  #Later we can allow the user to specify starting x,y coords for the images
  print("Inserting tracks/making images")
  nImages = config["mesoSPIM_params"]["num_slices_z"]

  #Create output dataset
  Nx = config["mesoSPIM_params"]["image_size_pixels"][1]
  Ny = config["mesoSPIM_params"]["image_size_pixels"][0]
  f = h5py.File("test.h5", "w") #TODO: use right output name
  dset = f.create_dataset(
    "data",
    shape=(nImages, Ny, Nx),
    dtype=np.float32,
    chunks=(1, Ny, Nx),
    compression="gzip"
  )

  #Slice and make your images
  for slice_num in range(0,nImages):
    print(f"On image {slice_num+1} or {nImages}")

    effective_pixel_size_um = config["mesoSPIM_params"]["pixel_size_um"]/config["mesoSPIM_params"]["magnification"]
    #Get bounds for this image
    x_img_size_um = config["mesoSPIM_params"]["image_size_pixels"][1]*effective_pixel_size_um
    y_img_size_um = config["mesoSPIM_params"]["image_size_pixels"][0]*effective_pixel_size_um
    z_img_sice_um = config["mesoSPIM_params"]["slice_depth_um"]
    x_min_um = 0 - x_img_size_um/2
    x_max_um = 0 + x_img_size_um/2
    y_min_um = 0 - y_img_size_um/2
    y_max_um = 0 + y_img_size_um/2
    z_min_um = 0 + slice_num*z_img_sice_um
    z_max_um = 0 + slice_num*z_img_sice_um + z_img_sice_um
    bounds_um = [x_min_um,x_max_um,y_min_um,y_max_um,z_min_um,z_max_um]

    #Generate tracks for recoils within this volume + some buffer in all directions
    recoils_for_image = trackGenerator.generateTracks(recoils,bounds_um,config,buffer_um=50)

    #Testing code for individual tracks
    '''
    import matplotlib.pyplot as plt
    for recoil in recoils_for_image:
      xs = []
      ys = []
      for t in recoil.tracks:
        for i in range(0,len(t.xs_nm)):
          xs.append(t.xs_nm[i])
          ys.append(t.ys_nm[i])
        plt.scatter(xs,ys)
      plt.show()
    '''

    #Generate image
    largest_psf_sigma_um = max(config["mesoSPIM_params"]["psf_sigma_xy_nm"],config["mesoSPIM_params"]["psf_sigma_z_nm"])*1e-3
    image = imageGenerator.generateMesoSPIMImage(recoils_for_image,bounds_um,config,buffer_um=5*largest_psf_sigma_um)
    print("Image generated!")
    
    #Plot, if requested
    plotUtils.plotImage(image, bounds_um, config, recoils=None,vmin=0.5, vmax=10000, logz=False)

    #Save image to output file
    dset[slice_num, :, :] = image.astype(np.float32)
    
    #Free up memory
    f.flush()
    del recoils_for_image
