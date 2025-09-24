from utils import configLoader, imageGenerator, trackProcessor, plotter
import sys
import os
import numpy as np
import h5py

os.environ["OMP_NUM_THREADS"] = '1'
if __name__ == "__main__":
  #Pass in config file
  configFilename = sys.argv[1]
  config = configLoader.loadConfig(configFilename)
  print("Loaded config!")

  #Load data, replace recoils with TRIM tracks. After this you can apply any kind of instrumentation post-processing needed
  trackInfo = trackProcessor.trackProcessor(config)
  print("Generated tracks!")

  #plotter.plotTracks(trackInfo)

  #Voxelize, apply noise, PSF, etc.
  #images contain simualted mesoSPIM images, maps includes indices of which track they correspond to, noise, etc.
  images,image_bounds_nm = imageGenerator.makeMesoSPIMImages(trackInfo,config)
  print("Made mesosSPIM images!")
  print(images.shape,image_bounds_nm.shape)
  

  # Write to HDF5 file
  '''
  with h5py.File("elastic.h5", "w") as f:
    # Create dataset with gzip compression
    dset = f.create_dataset(
        "dataset", 
        data=images,
        compression="gzip",      # or "lzf", "szip" (if supported)
        compression_opts=4,      # gzip level: 0–9 (higher = smaller, slower)
        chunks=True              # required for compression
    )
  '''
  #Plotting
  for i in range(images.shape[2]):
    image = images[:, :, i]  # slice in Z

    plotter.plotImage(image,image_bounds_nm[i],config,trackInfo,vmax=config.camera_well_depth,logy=True)
    #Plot combined slice

  
  '''
  depth = 25
  Nz = images.shape[2]  # total number of Z slices
  for i in range(0, Nz, depth):
    end = min(i + depth, Nz)

    #Combine images
    combined_image = np.sum(images[:, :, i:end], axis=2)

    #Calculate bounds--for x,y these are the same, we need the min/max z though
    min_z = np.min([image_bounds_nm[j][4] for j in range(i, end)])  # min z
    max_z = np.max([image_bounds_nm[j][5] for j in range(i, end)])  # max z
    bounds = [image_bounds_nm[0][0],image_bounds_nm[0][1],image_bounds_nm[0][2],image_bounds_nm[0][3],min_z,max_z]

    # ---- Plot ----
    plotter.plotImage(combined_image, bounds, config, trackInfo, vmax=config.camera_well_depth,logz=True)
  '''
