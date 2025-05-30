from utils import jsonLoader, dataLoader, imageGenerator, trackProcessor
import sys

#Pass in config file via terminal
configFilename = sys.argv[1]
config = jsonLoader.loadConfig(configFilename)

#Load trim sims, recoilTrees
trimData = dataLoader.loadTRIM(config)
recoilData = dataLoader.loadROOT(config)

#Replace recoils with TRIM tracks, voxelize
tracks = trackProcessor(recoilData,trimData,config)

#Apply noise, PSF, Beer's law, etc.
images = imageGenerator(tracks,config)

#Save output file
