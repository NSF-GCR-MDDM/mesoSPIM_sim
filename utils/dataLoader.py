import uproot as up
import numpy as np

def loadTrimSim(Trim_sims,trimTreeName):
  for sim in Trim_sims:
    trimFile = up.open(sim.input_file)
    tree = trimFile[trimTreeName]
    arrs = tree.arrays(["energy_keV","xs_nm","ys_nm","zs_nm","nVacs","dEs"],library="np")
    sim.energies_MeV = arrs["energy_keV"]/1000.
    sim.xs_nm = arrs["xs_nm"]
    sim.ys_nm = arrs["ys_nm"]
    sim.zs_nm = arrs["zs_nm"]
    sim.nVacancies = arrs["nVacs"]
    sim.dEs_MeV = arrs["dEs"]/1.e6 
    sim.isSorted = np.all(np.diff(sim.energies_MeV) >= 0)
    trimFile.close()
    print(f"Loaded {sim.input_file}")

def loadMCSim(config):
  for sim in config.MC_sims:
    mcSimFile = up.open(sim.input_file)
    tree = mcSimFile[config.mcTreeName]
    arrs = tree.arrays(["energy","x","y","z","u","v","w","pdgCode"],library="np")
    sim.energies_MeV = arrs["energy"]
    sim.xs_nm = arrs["x"]
    sim.ys_nm = arrs["y"]
    sim.zs_nm = arrs["z"]
    sim.us = arrs["u"]
    sim.vs = arrs["v"]
    sim.ws = arrs["w"]
    sim.pdg_codes = arrs["pdgCode"]
    mcSimFile.close()
    print(f"Loaded {sim.input_file}")
