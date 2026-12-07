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
    sys.exit(1)

  ###########################
  ##Validate top-level keys##
  ###########################
  required_keys = ["output_filename","vacancy_grid_size_nm","sources","trim_params","detector_type"]
  for key in required_keys:
    if key not in data:
      print(f"Error! Config missing required key: '{key}'")
      sys.exit(1)

  output_filename = data["output_filename"]
  if output_filename=="":
    print(f"Error! output_filename cannot be blank!")
    sys.exit(1)

  #0 disables binning. The comparison to pixel size is done in the detector block, where the pixel size is known
  if data["vacancy_grid_size_nm"] < 0:
    print(f"Error! vacancy_grid_size_nm must be >= 0 (0 disables binning), you put {data['vacancy_grid_size_nm']}")
    sys.exit(1)

  allowed_detector_types = ["mesoSPIM"]
  if not data["detector_type"] in allowed_detector_types:
    print(f"Error! Invalid detector type specified: '{data['detector_type']}!")
    print("Valid choices are:")
    for t in allowed_detector_types:
      print(t)
    sys.exit(1)

  #Set default values if not supplied from data file
  optional_top_keys = {"nThreads":1}
  for key in optional_top_keys:
    if not key in data:
      data[key] = optional_top_keys[key]

  ####################
  ##Validate sources##
  ####################
  allowed_source_types = ["external","radiogenic"]
  allowed_sampling = ["uniform","MC"]
  if len(data["sources"]) == 0:
    print("Error! 'sources' block is empty, need at least one source")
    sys.exit(1)

  #Flag used to decide whether any source needs MC sampling
  data["any_mc_sampling"] = False
  for sourceName,sourceParams in data["sources"].items():
    if "type" not in sourceParams:
      print(f"Error! Source '{sourceName}' missing required key: 'type'")
      sys.exit(1)
    if sourceParams["type"] not in allowed_source_types:
      print(f"Error! Source '{sourceName}' has invalid type '{sourceParams['type']}'. Valid types are: {allowed_source_types}")
      sys.exit(1)

    if sourceParams["type"] == "external":
      required_keys = ["filename","events_per_cm3_per_day","run_time_days","sampling"]
      for key in required_keys:
        if key not in sourceParams:
          print(f"Error! Source '{sourceName}' missing required key: '{key}'")
          sys.exit(1)
      if not os.path.exists(sourceParams["filename"]):
        print(f"Error! File {sourceParams['filename']} for source '{sourceName}' not found")
        sys.exit(1)
      if sourceParams["sampling"] not in allowed_sampling:
        print(f"Error! Source '{sourceName}' has invalid sampling '{sourceParams['sampling']}'. Valid choices are: {allowed_sampling}")
        sys.exit(1)
      if sourceParams["sampling"] == "MC":
        data["any_mc_sampling"] = True

    if sourceParams["type"] == "radiogenic":
      #TODO: Validate radiogenic source parameters (filename, PPM, atomic weight, sample age) once radiogenic sources are implemented
      if "material_density" not in data:
        print(f"Error! Source '{sourceName}' is radiogenic, which requires top-level 'material_density'")
        sys.exit(1)

  ############################
  ##Validate trim sims block##
  ############################
  required_keys = ["trim_folder","efficiency_folder","energy_precision_frac"]
  for key in required_keys:
    if key not in data["trim_params"]:
      print(f"Error! 'trim_params' block missing required '{key}' argument")
      sys.exit(1)
  if not os.path.isdir(data["trim_params"]["trim_folder"]):
    print(f"Error! trim_folder {data['trim_params']['trim_folder']} not found")
    sys.exit(1)
  if not os.path.isdir(data["trim_params"]["efficiency_folder"]):
    print(f"Warning: efficiency_folder {data['trim_params']['efficiency_folder']} not found, all recoils will use efficiency of 1")
  if not (0 < data["trim_params"]["energy_precision_frac"] < 1):
    print(f"Error! energy_precision_frac must be between 0 and 1, you put {data['trim_params']['energy_precision_frac']}")
    sys.exit(1)
  if not (0 < data["trim_params"]["energy_precision_frac"] < 1):
    print(f"Error! energy_precision_frac must be between 0 and 1, you put {data['trim_params']['energy_precision_frac']}")
    sys.exit(1)

  ################################
  ##Validate color centers block##
  ################################
  #Optional. Without it every vacancy counts with weight 1 (e.g. TEM-like, or to compare against aggregation)
  if "color_centers" not in data:
    print("No 'color_centers' block, all vacancies are counted")
  else:
    cc_block = data["color_centers"]
    for key in ["aggregation_radius_nm","visible_patterns"]:
      if key not in cc_block:
        print(f"Error! 'color_centers' block missing required '{key}' argument")
        sys.exit(1)
    if cc_block["aggregation_radius_nm"] <= 0:
      print(f"Error! aggregation_radius_nm must be > 0, you put {cc_block['aggregation_radius_nm']}")
      sys.exit(1)
    if len(cc_block["visible_patterns"]) == 0:
      print("Error! visible_patterns is empty, need at least one pattern")
      sys.exit(1)
    #Patterns are lists of vacancy Z, as stored in the TRIM library. Each pattern is sorted for matching
    for i, pattern in enumerate(cc_block["visible_patterns"]):
      if len(pattern) == 0:
        print("Error! visible_patterns contains an empty pattern")
        sys.exit(1)
      for Z in pattern:
        if not isinstance(Z, int) or Z < 1:
          print(f"Error! visible_patterns entries must be integer Z >= 1, you put {Z}")
          sys.exit(1)
      cc_block["visible_patterns"][i] = sorted(pattern)

  ################################
  ##Validate mesoSPIM parameters##
  ################################
  if "mesoSPIM_params" not in data:
    print("Error! Config missing required block: 'mesoSPIM_params'")
    sys.exit(1)
    
  mesoSPIM_block = data["mesoSPIM_params"]
  required_keys = ["camera","lens","emission_wavelength_nm","excitation_wavelength_nm","slice_depth_um","num_slices_z",
                   "enable_psf_blur","enable_dark_current","enable_readout_noise","exposure_time_sec","detected_photons_per_CC"]
  for key in required_keys:
    if key not in mesoSPIM_block:
      print(f"Error! Config block 'mesoSPIM_params' missing required key: '{key}'")
      sys.exit(1)
  #Check camera type
  if mesoSPIM_block["camera"] != "IRIS-15" and mesoSPIM_block["camera"] != "Orca-Quest2":
    print(f"Error! Valid cameras are 'IRIS-15' and 'Orca-Quest2', you put {mesoSPIM_block['camera']}")
    sys.exit(1)
  if mesoSPIM_block["lens"] != "10x" and mesoSPIM_block["lens"] != "5x":
    print(f"Error! Valid lens are '10x' and '5x', you put {mesoSPIM_block['lens']}")
    sys.exit(1)
  #Load default parameters
  mesoSPIM_block["NA_ill"] = 0.36 #Nikon
  if mesoSPIM_block["camera"]=="IRIS-15":
    camera_defaults = {"image_size_pixels": (5056, 2960),
                       "pixel_size_um": 4.25,
                       "dark_current": 0.5, #e- / pixel / sec
                       "readout_noise": 1.5,
                       "pixel_bit_depth": 2**16-1}
  elif mesoSPIM_block["camera"]=="Orca-Quest2":
    camera_defaults = {"image_size_pixels": (4096, 2304),
                       "pixel_size_um": 4.6,
                       "dark_current": 0.006, #e- / pixel / sec
                       "readout_noise": 0.3,
                       "pixel_bit_depth": 2**16-1}
  #Use camera defaults only for values the user didn't supply
  for key,value in camera_defaults.items():
    if key not in mesoSPIM_block:
      mesoSPIM_block[key] = value
  mesoSPIM_block["image_size_pixels"] = (mesoSPIM_block["image_size_pixels"][0],mesoSPIM_block["image_size_pixels"][1])

  mesoSPIM_block["n_det"] = 1.0
  if mesoSPIM_block["lens"]=="10x":
    mesoSPIM_block["magnification"] = 10.
    mesoSPIM_block["NA_det"] = 0.28
  else:
    mesoSPIM_block["magnification"] = 5.
    mesoSPIM_block["NA_det"] = 0.14

  #Warn if the vacancy grid is coarse compared to the pixel size
  #Small tolerance so a grid of exactly pixel/10 doesn't warn due to floating point rounding
  pixel_size_nm = mesoSPIM_block["pixel_size_um"]/mesoSPIM_block["magnification"]*1000.
  if data["vacancy_grid_size_nm"] > pixel_size_nm/10.*(1.+1e-6):
    print(f"Warning: vacancy_grid_size_nm ({data['vacancy_grid_size_nm']} nm) is larger than 1/10 of the pixel size ({pixel_size_nm/10.:.1f} nm)")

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