import json 
import sys
import uproot as up
import os

mcTreeName = "eventTree"
trimTreeName = "trimTree"

class TrimSim:
  def __init__(self,input_file,pdg_code,cc_per_vacancy):
    self.input_file = input_file
    self.pdg_code = pdg_code
    self.cc_per_vacancy = cc_per_vacancy
    self.energies_MeV = []
    self.xs_nm = []
    self.ys_nm = []
    self.zs_nm = []
    self.nVacancies = []
    self.depEnergies_MeV = []
    self.isSorted = False

class MCSim:
  def __init__(self,input_file,events_per_cm3_per_day,label):
    self.input_file = input_file
    self.events_per_cm3_per_day = events_per_cm3_per_day
    self.label = label
    self.energies_MeV = []
    self.pdg_codes = []
    self.xs_nm = []
    self.ys_nm = []
    self.zs_nm = []
    self.us = []
    self.vs = []
    self.ws = []

class Config:
  def __init__(self,output_name,crystal_dims_cm,run_time_days,MCSims_block,trim_block,mesoSPIM_block,plotting_block,nThreads,trimTreeName=trimTreeName,mcTreeName=mcTreeName):
    self.output_name = output_name
    self.crystal_dims_cm = crystal_dims_cm
    self.run_time_days = run_time_days
    self.trimTreeName = trimTreeName
    self.mcTreeName = mcTreeName
    self.nThreads = nThreads

    #Check all parameters provided, file names exist, tree exists within file, no duplicate labels
    self.MC_sims = []
    self.MC_sim_labels = []
    for sim in MCSims_block:
      MCSimObj = MCSim(sim["input_file"],sim["events_per_cm3_per_day"],sim["label"])
      if not MCSimObj.label in self.MC_sim_labels:
        self.MC_sim_labels.append(MCSimObj.label)
        self.MC_sims.append(MCSimObj)
      else:
        print(f"Error! MC sims CANNOT have duplicate labels! {MCSimObj.label} appears twice!")
        sys.exit()

    self.Trim_sims = []
    self.Trim_pdg_codes = []
    for sim in trim_block:
      TrimObj = TrimSim(sim["input_file"],sim["pdg_code"],sim["cc_per_vacancy"])
      if not TrimObj.pdg_code in self.Trim_pdg_codes:
        self.Trim_pdg_codes.append(TrimObj.pdg_code)
        self.Trim_sims.append(TrimObj)
      else:
        print(f"Error! Can only list one TRIM sim per PDG code! {TrimObj.pdg_code} appears twice!")
        sys.exit()
    
    self.image_size_pixels = mesoSPIM_block["image_size_pixels"]
    self.pixel_size_um = mesoSPIM_block["pixel_size_um"]
    self.num_slices_z = mesoSPIM_block["num_slices_z"]
    self.slice_depth_um = mesoSPIM_block["slice_depth_um"]
    self.psf_xy_um = mesoSPIM_block["psf_xy_um"]
    self.psf_z_um = mesoSPIM_block["psf_z_um"]
    self.exposure_time_s = mesoSPIM_block["noise_params"]["exposure_time_s"]
    self.readout_noise_rms = mesoSPIM_block["noise_params"]["readout_noise_rms"]
    self.dark_current_rate = mesoSPIM_block["noise_params"]["dark_current_rate"]
    self.enable_dark_current = mesoSPIM_block["noise_params"]["enable_dark_current"]
    self.enable_readout_noise = mesoSPIM_block["noise_params"]["enable_readout_noise"]


def loadConfig(filename):
  try:
    with open(filename, "r") as f:
      data = json.load(f)
  except Exception as e:
    print(f"Error reading input file {filename}: {e}")
    sys.exit()

  # Validate top-level keys
  required_keys = ["output_name","crystal_dims_cm","run_time_days","mc_sim_params", "trim_params", "mesoSPIM_params"]
  for key in required_keys:
    if key not in data:
      print(f"Error! Config missing required key: '{key}'")
      sys.exit(1)

  if "nThreads" in data:
    nThreads = data["nThreads"]
  else:
    nThreads = 1

  outputName = data["output_name"]
  if outputName=="":
    print(f"Error! output_name is {outputName}, cannot be blank!")
    sys.exit()

  crystal_dims_cm = data["crystal_dims_cm"]
  if not len(crystal_dims_cm)==3:
    print("Error! Must pass in three dimensions for crystal size.")
    sys.exit() #TODO catch negative vals? TODO: Check crystal size > imaged size

  runTimeDays = data["run_time_days"]
  if float(runTimeDays)<=0:
    print(f"Error! run_time_days must be greater than zero, not {runTimeDays}!")
    sys.exit()

  MCSims_block = data["mc_sim_params"]
  required_keys = ["input_file","events_per_cm3_per_day","label"]
  for sim in MCSims_block:
    for key in required_keys:
      if key not in sim:
        print(f"Error! Config missing required key: '{key}'")
        sys.exit(1)
    if not os.path.exists(sim["input_file"]):
      print(f"Error! MC input file {sim['input_file']} does not exist!")
      sys.exit()
    if not float(sim["events_per_cm3_per_day"]) >=0:
      print(f"Error! events_per_cm3_per_day for f{sim['input_file']} must be >= 0, currently set to {sim['events_per_cm3_per_day']}")
      sys.exit()
    with up.open(sim["input_file"]) as f:
      if mcTreeName not in f:
        print(f"{mcTreeName} not found in {sim['input_file']}")
        sys.exit()

  trim_block = data["trim_params"]
  required_keys = ["pdg_code","input_file","cc_per_vacancy"]
  for sim in trim_block:
    for key in required_keys:
      if key not in sim:
        print(f"Error! Config missing required key: '{key}'")
        sys.exit(1)
    if not os.path.exists(sim["input_file"]):
      print(f"Error! Trim input file {sim['input_file']} does not exist!")
      sys.exit()
    if not float(sim["cc_per_vacancy"]) >=0:
      print(f"Error! cc_per_vacancy for f{sim['input_file']} must be >= 0, currently set to {sim['cc_per_vacancy']}")
      sys.exit()
    with up.open(sim["input_file"]) as f:
      if trimTreeName not in f:
        print(f"{trimTreeName} not found in {sim['input_file']}")
        sys.exit()
  
  #TODO Check parameters here
  mesoSPIM_block = data["mesoSPIM_params"]
  required_keys = ["image_size_pixels","pixel_size_um","num_slices_z","slice_depth_um","psf_xy_um","psf_z_um","noise_params"]
  for key in required_keys:
    if key not in mesoSPIM_block:
      print(f"Error! Config missing required key: '{key}'")
      sys.exit(1)
  required_keys = ["exposure_time_s","readout_noise_rms","dark_current_rate","enable_dark_current","enable_readout_noise"]
  for key in required_keys:
    if key not in mesoSPIM_block["noise_params"]:
      print(f"Error! Config missing required key: '{key}'")
      sys.exit(1)

  plotting_block = data["plottingParams"]
  required_keys = ["color_mode"]
  for key in required_keys:
    if key not in plotting_block:
      print(f"Error! Config missing required key: '{key}'")
      sys.exit(1)

  config = Config(outputName,crystal_dims_cm,runTimeDays,MCSims_block,trim_block,mesoSPIM_block,plotting_block,nThreads)
  return config