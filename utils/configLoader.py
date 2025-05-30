import json 
import sys
import uproot as up

class Config:
  def __init__(self,outputName,MCSims_block,trim_block,mesoSPIM_block,plotting_block):
    self.outputName = outputName

    #Check all parameters provided, file names exist, tree exists within file, no duplicate labels
    self.MC_sims = []
    for sim in MCSims_block:
      print()

    #Check all parameters provided, trimFile exists, tree exists, set default value for fudgeFactor
    for trimSim in trim_block:
      print()

    #Load up default values if keys not present in mesoSPIMParams, PSFParams, noiseParams

    #Set default plottingParams if keys not present



def loadConfig(filename):
  try:
    with open(filename, "r") as f:
      data = json.load(f)
  except Exception as e:
    print(f"Error reading input file {filename}: {e}")
    sys.exit()

  # Validate top-level keys
  required_keys = ["outputName", "MCSimParams", "trimParams", "mesoSPIMParams"]
  for key in required_keys:
    if key not in data:
      print(f"Error! Config missing required key: '{key}'")
      sys.exit(1)

  outputName = data["outputName"]
  MCSims_block = data["MCSimParams"]
  trim_block = data["trimParams"]
  mesoSPIM_block = data["mesoSPIMParams"]
  plotting_block = data["plottingParams"]
  config = Config(outputName,MCSims_block,trim_block,mesoSPIM_block,plotting_block)
  return config