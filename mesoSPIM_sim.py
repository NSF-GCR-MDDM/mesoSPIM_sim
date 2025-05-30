from utils import jsonLoader, dataLoader, imageGenerator, trackProcessor
import sys

#Pass in config file via terminal
configFilename = sys.argv[1]
configDict = jsonLoader.loadConfig(configFilename)

#Load trim sims, recoilTrees
trimDataDict = dataLoader.loadTRIM(configDict)
recoilDataDict = dataLoader.loadROOT(configDict)

#Replace recoils with TRIM tracks, voxelize
tracks = trackProcessor(recoilDataDict,trimDataDict,configDict)

#Apply noise, PSF, Beer's law, etc.
images = imageGenerator(tracks)

#Save output file
