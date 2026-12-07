import uproot as up
import numpy as np
import awkward as ak
import os 
import h5py

#Load a G4 recoilTree (one event per entry, one vector element per recoil) into flat per-recoil numpy arrays, converted to internal units
def loadRecoilTree(filename):
  with up.open(filename) as f:
    arrs = f["recoilTree"].arrays(["historyNum","pdgCode","energy","x","y","z","u","v","w","time","recoilIndex","parent_recoilIndex","isBookkeeper"], library="ak")
  
  #Number of recoils in each event, used to repeat historyNum once per recoil
  counts = ak.to_numpy(ak.num(arrs["energy"]))

  data = {}
  data["historyNum"] = np.repeat(ak.to_numpy(arrs["historyNum"]), counts)
  data["pdgCode"] = ak.to_numpy(ak.flatten(arrs["pdgCode"]))
  data["KE_MeV"] = ak.to_numpy(ak.flatten(arrs["energy"]))
  data["x_nm"] = ak.to_numpy(ak.flatten(arrs["x"]))*1e6 #mm to nm
  data["y_nm"] = ak.to_numpy(ak.flatten(arrs["y"]))*1e6 #mm to nm
  data["z_nm"] = ak.to_numpy(ak.flatten(arrs["z"]))*1e6 #mm to nm
  data["u"] = ak.to_numpy(ak.flatten(arrs["u"]))
  data["v"] = ak.to_numpy(ak.flatten(arrs["v"]))
  data["w"] = ak.to_numpy(ak.flatten(arrs["w"]))
  data["time_sec"] = ak.to_numpy(ak.flatten(arrs["time"]))*1e-9 #ns to s
  data["recoilIndex"] = ak.to_numpy(ak.flatten(arrs["recoilIndex"]))
  data["parentRecoilIndex"] = ak.to_numpy(ak.flatten(arrs["parent_recoilIndex"]))
  data["isBookkeeper"] = ak.to_numpy(ak.flatten(arrs["isBookkeeper"]))

  print(f"Loaded {filename}")
  return data

#Load an efficiency curve (<pdg>.csv: ion energy in keV, efficiency) into energies in MeV and efficiencies.
#If efficiency curve doesn't exist, return efficiency=1
def loadEfficiencyCurve(filename):
  if not os.path.exists(filename):
    energies_MeV = np.array([0.])
    efficiencies = np.array([1.])
  else:
    eff = np.loadtxt(filename, delimiter=",", skiprows=1)
    energies_MeV = eff[:,0]/1e3 #keV to MeV
    efficiencies = eff[:,1]
  return energies_MeV, efficiencies

#Load only pdgCode and energy from a G4 damageTree, and return the highest damage segment energy (MeV) for each PDG code
def loadMaxEnergiesByPDG(filename):
  with up.open(filename) as f:
    arrs = f["damageTree"].arrays(["pdgCode","energy"], library="np")
  pdgs = arrs["pdgCode"]
  energies_MeV = arrs["energy"]

  max_energies = {}
  for pdg in np.unique(pdgs):
    max_energies[int(pdg)] = energies_MeV[pdgs == pdg].max()
  return max_energies

#Compute the furthest any vacancy lands from its track start, over TRIM tracks at the highest energy of each PDG
#TRIM files are <pdg>.h5 in trim_folder. PDGs without a TRIM file are skipped
def loadMaxTrackReach(trim_folder,max_energies_by_pdg,energy_precision_frac):
  max_reach_nm = 0.
  for pdg,max_energy_MeV in max_energies_by_pdg.items():
    trimPath = os.path.join(trim_folder,str(pdg)+".h5")
    if not os.path.exists(trimPath):
      continue
    with h5py.File(trimPath,"r") as f:
      trim_energies_MeV = f["ionEnergy_eV"][:]/1e6
      #If the highest energy is above the TRIM library, use the library's highest energy tracks
      energy_MeV = min(max_energy_MeV, trim_energies_MeV.max())
      track_indices = np.where(np.abs(trim_energies_MeV - energy_MeV) <= energy_precision_frac*energy_MeV)[0]
      for idx in track_indices:
        xs = f["xs_nm"][idx]
        if len(xs) == 0:
          continue
        reach_nm = np.sqrt(xs**2 + f["ys_nm"][idx]**2 + f["zs_nm"][idx]**2).max()
        max_reach_nm = max(max_reach_nm, reach_nm)
  return max_reach_nm

#Load a G4 damageTree (one row per damage segment) into flat per-segment numpy arrays, converted to internal units
#endEnergy and endX/Y/Z are only meaningful where isInterrupted is 1. pdgCode 0 rows are standalone vacancies
def loadDamageTree(filename):
  with up.open(filename) as f:
    arrs = f["damageTree"].arrays(["historyNum","damageIndex","recoilIndex","pdgCode","energy","endEnergy",
                                   "x","y","z","u","v","w","time","potentialVacancy","targetZ","targetA",
                                   "attachmentSegmentIndex","isInterrupted","endX","endY","endZ"], library="np")

  data = {}
  data["historyNum"] = arrs["historyNum"]
  data["damageIndex"] = arrs["damageIndex"]
  data["recoilIndex"] = arrs["recoilIndex"]
  data["pdgCode"] = arrs["pdgCode"]
  data["KE_MeV"] = arrs["energy"]
  data["endKE_MeV"] = arrs["endEnergy"]
  data["x_nm"] = arrs["x"]*1e6 #mm to nm
  data["y_nm"] = arrs["y"]*1e6 #mm to nm
  data["z_nm"] = arrs["z"]*1e6 #mm to nm
  data["u"] = arrs["u"]
  data["v"] = arrs["v"]
  data["w"] = arrs["w"]
  data["time_sec"] = arrs["time"]*1e-9 #ns to s
  data["potentialVacancy"] = arrs["potentialVacancy"]
  data["targetZ"] = arrs["targetZ"]
  data["targetA"] = arrs["targetA"]
  data["attachmentSegmentIndex"] = arrs["attachmentSegmentIndex"]
  data["isInterrupted"] = arrs["isInterrupted"]
  data["endX_nm"] = arrs["endX"]*1e6 #mm to nm
  data["endY_nm"] = arrs["endY"]*1e6 #mm to nm
  data["endZ_nm"] = arrs["endZ"]*1e6 #mm to nm

  print(f"Loaded {filename}")
  return data