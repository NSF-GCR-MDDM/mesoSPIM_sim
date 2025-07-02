import uproot as up
import numpy as np
import h5py
import sys

def loadTrimSim(Trim_sims):
  required_keys = ["energies_eV", "xs_nm", "ys_nm", "zs_nm", "nVacs"]

  for sim in Trim_sims:
    sim.h5file = h5py.File(sim.input_file, "r")
    keys_present = list(sim.h5file.keys())

    # Check for missing datasets
    missing = [k for k in required_keys if k not in keys_present]
    if missing:
      print(f"Warning: {sim.input_file} is missing datasets: {missing}")
      print("Available keys are:")
      for key in keys_present:
        print("\t", key)
      sys.exit(1)
      
    sim.energies_eV = sim.h5file["energies_eV"][:]
    sim.energies_MeV = sim.energies_eV / 1.e6
    sim.isSorted = np.all(np.diff(sim.energies_MeV) >= 0)

    sim.xs_nm_dset = sim.h5file.get("xs_nm", None)
    sim.ys_nm_dset = sim.h5file.get("ys_nm", None)
    sim.zs_nm_dset = sim.h5file.get("zs_nm", None)
    sim.nVacs_dset = sim.h5file.get("nVacs", None)
    print(f"Loaded {sim.input_file}")

def loadMCSim(config):
  for sim in config.MC_sims:
    mcSimFile = up.open(sim.input_file)
    tree = mcSimFile[config.mcTreeName]
    arrs = tree.arrays(["historyNum","energy","x","y","z","u","v","w","pdgCode"],library="np")
    sim.energies_MeV = arrs["energy"]

    #If from_mc, then we will get mins and maxs of the x,y,z, and offset all the arrays so the center is at (0,0,0)
    if sim.position_sampling == "from_mc":
      # Center the (x, y, z) positions around (0, 0, 0)
      xs = arrs["x"]
      ys = arrs["y"]
      zs = arrs["z"]
      x_center = (xs.max() + xs.min()) / 2
      y_center = (ys.max() + ys.min()) / 2
      z_center = (zs.max() + zs.min()) / 2
      sim.xs_nm = xs - x_center
      sim.ys_nm = ys - y_center
      sim.zs_nm = zs - z_center
    #Otherwise we'll uniformly sample our crystal to get the dimensions. We don't need the x,y,z lists
    #but we'll keep anyway
    else:
      sim.xs_nm = None
      sim.ys_nm = None
      sim.zs_nm = None

    sim.historyNum = arrs["historyNum"]
    sim.us = arrs["u"]
    sim.vs = arrs["v"]
    sim.ws = arrs["w"]
    sim.pdg_codes = arrs["pdgCode"]
    mcSimFile.close()
    print(f"Loaded {sim.input_file}")
