import json 
import sys
import os
import math

def loadConfig(filename):
  try:
    with open(filename, "r") as f:
      lines = f.readlines()
    lines = [line.split("//", 1)[0] for line in lines]  #drop comments
    text = "".join(lines)
    data = json.loads(text)
  except Exception as e:
    print(f"Error reading input file {filename}: {e}")
    sys.exit()

  ###########################
  ##Validate top-level keys##
  ###########################
  required_keys = ["output_filename","crystal_dims_cm","trim_params", "detector_type"]
  for key in required_keys:
    if key not in data:
      print(f"Error! Config missing required key: '{key}'")
      sys.exit()

  output_filename = data["output_filename"]
  if output_filename=="":
    print(f"Error! output_prefix is {output_filename}, cannot be blank!")
    sys.exit()

  crystal_dims_cm = data["crystal_dims_cm"]
  if not len(crystal_dims_cm)==3:
    print("Error! Must pass in three dimensions for crystal size.")
    sys.exit()

  allowed_detector_types = ["mesoSPIM","TEM"]
  if not data["detector_type"] in allowed_detector_types:
    print(f"Error! Invalid detector type specified: '{data['detector_type']}!")
    print("Valid choices are:")
    for t in allowed_detector_types:
      print(t)
    sys.exit()

  #Set default values if not supplied from data file
  optional_top_keys = {"nThreads":1,"loadIntoMemory":False}
  for key in optional_top_keys:
    if not key in data:
      data[key] = optional_top_keys[key]

  ############################
  ##Parse radiogenic sources##
  ############################
  if "radiogenic_sources" in data:
    decayDataFolder = data["radiogenic_sources"]["decay_data_folder"]
    for isotope,params in data["radiogenic_sources"]["isotopes"].items():
      fname = os.path.join(decayDataFolder,isotope+".h5")
      if not os.path.exists(fname):
        print(f"File {fname} requested for radiogenic source generation but not found")
        sys.exit()

  #######################
  ##Parse other sources##
  #######################
  if "external_sources" in data:
    sources = [key or key in data["external_sources"].keys()]
    for source in sources:
      required_keys = ["filename","events_per_cm3_per_day","sampling"]
      #TODO: Here
      
  ############################
  ##Validate trim sims block##
  ############################
  if not "trim_folder" in data["trim_params"]:
    print("Error! 'trim_params' block missing required 'trim_folder' argument")
    sys.exit()
  #TODO: Check directory exists
      
  ################################
  ##Validate mesoSPIM parameters##
  ################################
  mesoSPIM_block = data["mesoSPIM_params"]
  required_keys = ["camera","lens","emission_wavelength_nm","excitation_wavelength_nm","slice_depth_um","num_slices_z",
                   "enable_psf_blur","enable_dark_current","enable_readout_noise","exposure_time_sec","detected_photons_per_CC"]
  for key in required_keys:
    if key not in mesoSPIM_block:
      print(f"Error! Config block 'mesoSPIM_params' missing required key: '{key}'")
      sys.exit()
  #Check camera type
  if mesoSPIM_block["camera"] != "IRIS-15" and mesoSPIM_block["camera"] != "Orca-Quest2":
    print(f"Error! Valid cameras are 'IRIS-15' and 'Orca-Quest2', you put {mesoSPIM_block['camera']}")
    sys.exit()
  if mesoSPIM_block["lens"] != "10x" and mesoSPIM_block["lens"] != "5x":
    print(f"Error! Valid lens are '10x' and '5x', you put {mesoSPIM_block['lens']}")
    sys.exit()
  #Load default parameters
  mesoSPIM_block["NA_ill"] = 0.36 #Nikon
  if mesoSPIM_block["camera"]=="IRIS-15":
    mesoSPIM_block["image_size_pixels"] = (5056, 2960)
    mesoSPIM_block["pixel_size_um"] = 4.25
    mesoSPIM_block["dark_current"] = 0.5 #e- / pixel / sec
    mesoSPIM_block["readout_noise"] = 1.5
    mesoSPIM_block["pixel_bit_depth"] = 2**16-1
  elif mesoSPIM_block["camera"]=="Orca-Quest2":
    mesoSPIM_block["image_size_pixels"] = (4096, 2304)
    mesoSPIM_block["pixel_size_um"] = 4.6
    mesoSPIM_block["dark_current"] = 0.006 #e- / pixel / sec
    mesoSPIM_block["readout_noise"] = 0.3
    mesoSPIM_block["pixel_bit_depth"] = 2**16-1
    #Overrides/determine whether to use input values or calculate the following parameters
    if "image_size_pixels" in mesoSPIM_block:
      mesoSPIM_block["image_size_pixels"] = (mesoSPIM_block["image_size_pixels"][0],mesoSPIM_block["image_size_pixels"][1])
    mesoSPIM_block["n_det"] = 1.0
    if mesoSPIM_block["lens"]=="10x":
      mesoSPIM_block["magnification"] = 10.
      mesoSPIM_block["NA_det"] = 0.28
    else:
      mesoSPIM_block["magnification"] = 5.
      mesoSPIM_block["NA_det"] = 0.14
    #If no PSF provided, calculate the ideal case from 
    #"Realisation of a Digitally Scanned Laser Light Sheet Fluorescence Microscope (DSLM) with determination of System Resolution"
    #James Anthony Seyforth, King's College, 2016
    #Equations 18 and 19
    if "psf_sigma_xy_nm" in mesoSPIM_block:
      mesoSPIM_block["psf_sigma_xy_nm"] = mesoSPIM_block["psf_sigma_xy_nm"]
    else:
      mesoSPIM_block["psf_sigma_xy_nm"] =  0.21 * mesoSPIM_block["emission_wavelength_nm"]/float(mesoSPIM_block["NA_det"])
    if "psf_sigma_z_nm" in mesoSPIM_block:
      mesoSPIM_block["psf_sigma_z_nm"] = mesoSPIM_block["psf_sigma_z_nm"]
    else:
      t1 = math.pow(mesoSPIM_block["NA_ill"]/(0.21 * mesoSPIM_block["excitation_wavelength_nm"]),2)
      theta_det = math.asin(mesoSPIM_block["NA_det"]/mesoSPIM_block["n_det"])
      t2 = math.pow(mesoSPIM_block["n_det"] * (1 - math.cos(theta_det)) / (0.34 * mesoSPIM_block["emission_wavelength_nm"]),2)
      mesoSPIM_block["psf_sigma_z_nm"] = 1/math.sqrt(t1 + t2)

  return data