from utils import configLoader, dataLoader, imageGenerator, trackProcessor
import sys
import os

os.environ["OMP_NUM_THREADS"] = '1'
#Pass in config file via terminal
configFilename = sys.argv[1]
config = configLoader.loadConfig(configFilename)
print("Loaded config!")

#Load trim sims, recoilTrees
dataLoader.loadTrimSim(config.Trim_sims,config.trimTreeName)
recoilData = dataLoader.loadMCSim(config)
print("Loaded mc sim and trim files!")

#Replace recoils with TRIM tracks. After this you can apply any kind of instrumentation post-processing needed
trackInfo = trackProcessor.trackProcessor(config)
print("Generated tracks!")

#Voxelize, apply noise, PSF, etc.
#images contain simualted mesoSPIM images, maps includes indices of which track they correspond to, noise, etc.
images,source_maps,pdg_maps = imageGenerator.makeMesoSPIMImages(trackInfo,config)
print("Made mesosSPIM images!")

#Save output file
