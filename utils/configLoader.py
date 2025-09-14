import json 
import sys
import uproot as up
import os
import time
import numpy as np
import matplotlib.pyplot as plt


class TrimSimInfo:
  def __init__(self,*,input_file,pdgCode,cc_per_vacancy):
    self.input_file = input_file
    self.pdgCode = pdgCode
    self.cc_per_vacancy = cc_per_vacancy

class MCSimInfo:
  def __init__(self,*,input_file,events_per_cm3_per_day,position_sampling,label):
    self.input_file = input_file
    self.events_per_cm3_per_day = events_per_cm3_per_day
    self.position_sampling = position_sampling
    self.label = label
    self.mcTreeName = "recoilTree" #TODO add this as key
    with up.open(input_file) as f:
      if self.mcTreeName not in f:
        print(f"{self.mcTreeName} not found in {input_file}")
        sys.exit()

class Config:
  def __init__(self,*,output_prefix,crystal_dims_cm,run_time_days,optional_top_keys,
               MCSims_block,trim_block,mesoSPIM_block,plotting_block,select_only_code=None):
    self.output_prefix = output_prefix
    self.crystal_dims_cm = crystal_dims_cm
    self.run_time_days = run_time_days
    self.nThreads = optional_top_keys["nThreads"]
    self.seed = optional_top_keys["seed"]
    self.loadIntoMemory = optional_top_keys["loadIntoMemory"]
    np.random.seed(self.seed)

    #OPTIONAL PARAMS
    self.select_only_code = select_only_code

    #Check all parameters provided, file names exist, tree exists within file, no duplicate labels
    self.MCSimInfos = []
    MCSimLabels = []
    for sim in MCSims_block:
      info = MCSimInfo(input_file = sim["input_file"],events_per_cm3_per_day=sim["events_per_cm3_per_day"],
                       label=sim["label"],position_sampling=sim["position_sampling"])
      if not info.label in MCSimLabels:
        MCSimLabels.append(info.label)
        self.MCSimInfos.append(info)
      else:
        print(f"Error! MC sims CANNOT have duplicate labels! {info.label} appears twice!")
        sys.exit()

    self.TrimSimInfos = []
    self.TrimPDGCodes = []
    for sim in trim_block:
      info = TrimSimInfo(input_file=sim["input_file"],pdgCode=sim["pdgCode"],cc_per_vacancy=sim["cc_per_vacancy"])
      if not info.pdgCode in self.TrimPDGCodes:
        self.TrimPDGCodes.append(info.pdgCode)
        self.TrimSimInfos.append(info)
      else:
        print(f"Error! Can only list one TRIM sim per PDG code! {info.pdgCode} appears twice!")
        sys.exit()
    
    #Camera settings
    self.exposure_time_sec = mesoSPIM_block["exposure_time_sec"]
    self.enable_dark_current = mesoSPIM_block["enable_dark_current"]
    self.enable_readout_noise = mesoSPIM_block["enable_readout_noise"]
    self.enable_psf_blur = mesoSPIM_block["enable_psf_blur"]
    self.slice_depth_um = mesoSPIM_block["slice_depth_um"]
    self.num_slices_z = mesoSPIM_block["num_slices_z"]
    self.emission_wavelength_nm = mesoSPIM_block["emission_wavelength_nm"]
    self.excitation_wavelength_nm = mesoSPIM_block["excitation_wavelength_nm"]
    self.detected_photons_per_CC = int(mesoSPIM_block["detected_photons_per_CC"])
    self.NA_ill = 0.36 #Nikon
    if mesoSPIM_block["camera"]=="IRIS-15":
      self.image_size_pixels = (5056, 2960)
      self.pixel_size_um = 4.25
      self.dark_current = 0.5 #e- / pixel / sec
      self.readout_noise = 1.5
      self.camera_well_depth = 13000
    else:
      self.image_size_pixels = (4096, 2304)
      self.pixel_size_um = 4.6
      self.dark_current = 0.006 #e- / pixel / sec
      self.readout_noise = 0.3
      self.camera_well_depth = 7000
    if "image_size_pixels" in mesoSPIM_block:
      self.image_size_pixels = (mesoSPIM_block["image_size_pixels"][0],mesoSPIM_block["image_size_pixels"][1])
    if "psf_sigma_xy_nm" in mesoSPIM_block:
      self.psf_sigma_xy_nm = mesoSPIM_block["psf_sigma_xy_nm"]
    else:
      self.psf_sigma_xy_nm = 0
    if "psf_sigma_z_nm" in mesoSPIM_block:
      self.psf_sigma_z_nm = mesoSPIM_block["psf_sigma_z_nm"]
    else:
      self.psf_sigma_z_nm = 0

    self.n_det = 1.0
    if mesoSPIM_block["lens"]=="10x":
      self.magnification = 10.
      self.NA_det = 0.28
    else:
      self.magnification = 5.
      self.NA_det = 0.14

    self.show_colormap = plotting_block["show_colormap"]
    self.colormap_name = plotting_block["colormap_name"]
    self.plot_vectors = plotting_block["plot_vectors"]



#TODO: Additional error/validation checking of passed in arguments
def loadConfig(filename):
  try:
    with open(filename, "r") as f:
      data = json.load(f)
  except Exception as e:
    print(f"Error reading input file {filename}: {e}")
    sys.exit()

  # Validate top-level keys
  required_top_keys = ["output_prefix","crystal_dims_cm","run_time_days","mc_sim_params",
                       "trim_params", "mesoSPIM_params", "plotting_params"]
  for key in required_top_keys:
    if key not in data:
      print(f"Error! Config missing required key: '{key}'")
      sys.exit(1)

  output_prefix = data["output_prefix"]
  if output_prefix=="":
    print(f"Error! output_prefix is {output_prefix}, cannot be blank!")
    sys.exit()

  crystal_dims_cm = data["crystal_dims_cm"]
  if not len(crystal_dims_cm)==3:
    print("Error! Must pass in three dimensions for crystal size.")
    sys.exit() #TODO catch negative vals? TODO: Check crystal size > imaged size


  runTimeDays = data["run_time_days"]
  if float(runTimeDays)<=0:
    print(f"Error! run_time_days must be greater than zero, not {runTimeDays}!")
    sys.exit()

  default_seed = int.from_bytes(os.urandom(4), 'little') ^ int(time.time()*1e6)
  optional_top_keys = {"nThreads":1,"seed":default_seed,"loadIntoMemory":False}
  for key in optional_top_keys:
    if key in data:
      optional_top_keys[key] = data[key]

  if "select_only_code" in data:
    select_only_code = int(data["select_only_code"])
  else:
    select_only_code = None

  # Validate MC sims block
  MCSims_block = data["mc_sim_params"]
  required_keys = ["input_file","events_per_cm3_per_day","position_sampling","label",]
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
    if not sim["position_sampling"] in ["uniform","from_mc"]:
      print(f"Error! position_sampling options are 'uniform' or 'from_mc', current value is {sim['position_sampling']}")
      sys.exit()

  # Validate trim sims block
  trim_block = data["trim_params"]
  required_keys = ["pdgCode","input_file","cc_per_vacancy"]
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
      
  #Validate mesoSPIM parameters 
  mesoSPIM_block = data["mesoSPIM_params"]
  required_keys = ["camera","lens","emission_wavelength_nm","excitation_wavelength_nm","slice_depth_um","num_slices_z","enable_psf_blur","enable_dark_current","enable_readout_noise","exposure_time_sec","detected_photons_per_CC"]
  for key in required_keys:
    if key not in mesoSPIM_block:
      print(f"Error! Config missing required key: '{key}'")
      sys.exit(1)
  if mesoSPIM_block["camera"] != "IRIS-15" and mesoSPIM_block["camera"] != "Orca-Quest2":
    print(f"Error! Valid cameras are 'IRIS-15' and 'Orca-Quest2', you put {mesoSPIM_block['camera']}")
    sys.exit(1)
  if mesoSPIM_block["lens"] != "10x" and mesoSPIM_block["lens"] != "5x":
    print(f"Error! Valid lens are '10x' and '5x', you put {mesoSPIM_block['lens']}")
    sys.exit(1)

  #Validate plotting parameters
  plotting_block = data["plotting_params"]
  required_keys = ["show_colormap","colormap_name","plot_vectors"]
  for key in required_keys:
    if key not in plotting_block:
      print(f"Error! Config missing required key: '{key}'")
      sys.exit(1)
  valid_colormaps = plt.colormaps()
  if not plotting_block["colormap_name"] in valid_colormaps:
    print(f"Error! {plotting_block['colormap_name']} not valid! Valid colormaps are:")
    print(valid_colormaps)
    sys.exit()

  config = Config(output_prefix=output_prefix,crystal_dims_cm=crystal_dims_cm,
                  run_time_days=runTimeDays,optional_top_keys = optional_top_keys,
                  MCSims_block=MCSims_block,trim_block=trim_block,mesoSPIM_block=mesoSPIM_block,plotting_block=plotting_block,
                  select_only_code=select_only_code)
  return config