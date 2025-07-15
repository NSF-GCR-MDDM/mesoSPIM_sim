from utils import configLoader, dataLoader, imageGenerator, trackProcessor, plotter
import sys
import os
import numpy as np

#TODO:
# - 1D histograms
# - Plotting options -- colors based on source (arrows), colors based on PDG + arrows

#If using multithreading in python, explicitly set this to '1'
os.environ["OMP_NUM_THREADS"] = '1'
if __name__ == "__main__":
  #Pass in config file via terminal
  configFilename = sys.argv[1]
  config = configLoader.loadConfig(configFilename)
  print("Loaded config!")

  #Load trim sims, recoilTrees
  dataLoader.loadTrimSim(config.Trim_sims)
  recoilData = dataLoader.loadMCSim(config)
  print("Loaded mc sim and trim files!")

  #Replace recoils with TRIM tracks. After this you can apply any kind of instrumentation post-processing needed
  trackInfo = trackProcessor.trackProcessor(config)
  print("Generated tracks!")

  #Voxelize, apply noise, PSF, etc.
  #images contain simualted mesoSPIM images, maps includes indices of which track they correspond to, noise, etc.
  images = imageGenerator.makeMesoSPIMImages(trackInfo,config)
  print("Made mesosSPIM images!")

  #Plotting
  #Get max for plotting
  #Single images
  #for z_idx in range(0,images.shape[2]):
  #  print(np.count_nonzero(images[:,:,z_idx]))
  #  plotter.plotImage(images[:,:,z_idx].T,config,vmax=config.camera_well_depth)

  #Plot stacks of 5 images
  images_to_stack=25
  plotter.stackPlotter(images,images_to_stack,config)