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
import awkward as ak

def loadMCSim(config):
  for sim in config.MC_sims:
    mcSimFile = up.open(sim.input_file)
    tree = mcSimFile[config.mcTreeName]
    arrs = tree.arrays(["historyNum","energy","x","y","z","u","v","w","pdgCode"], library="ak")

    # Check if jagged (Geant4-style) or flat (MCNP-style)
    is_jagged = isinstance(arrs["x"].layout, ak.contents.ListOffsetArray)

    if is_jagged:
      sim.energies_MeV = ak.flatten(arrs["energy"], axis=1)
      sim.pdg_codes = ak.flatten(arrs["pdgCode"], axis=1)
      sim.xs_nm = ak.flatten(arrs["x"], axis=1)
      sim.ys_nm = ak.flatten(arrs["y"], axis=1)
      sim.zs_nm = ak.flatten(arrs["z"], axis=1)
      sim.us = ak.flatten(arrs["u"], axis=1)
      sim.vs = ak.flatten(arrs["v"], axis=1)
      sim.ws = ak.flatten(arrs["w"], axis=1)

      # Repeat historyNum to match flattened arrays
      sim.historyNum = ak.flatten(ak.broadcast_arrays(arrs["historyNum"], arrs["x"])[0], axis=1)

    else:
      # Already flat (MCNP-style)
      sim.energies_MeV = arrs["energy"]
      sim.pdg_codes = arrs["pdgCode"]
      sim.xs_nm = arrs["x"]
      sim.ys_nm = arrs["y"]
      sim.zs_nm = arrs["z"]
      sim.us = arrs["u"]
      sim.vs = arrs["v"]
      sim.ws = arrs["w"]
      sim.historyNum = arrs["historyNum"]

    # Position handling
    if sim.position_sampling == "from_mc" and sim.xs_nm is not None:
      x_center = (sim.xs_nm.max() + sim.xs_nm.min()) / 2
      y_center = (sim.ys_nm.max() + sim.ys_nm.min()) / 2
      z_center = (sim.zs_nm.max() + sim.zs_nm.min()) / 2
      sim.xs_nm = sim.xs_nm - x_center
      sim.ys_nm = sim.ys_nm - y_center
      sim.zs_nm = sim.zs_nm - z_center
    else:
      sim.xs_nm = None
      sim.ys_nm = None
      sim.zs_nm = None

    mcSimFile.close()
    print(f"Loaded {sim.input_file}")

