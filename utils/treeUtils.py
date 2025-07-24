import numpy as np
import h5py
import uproot

class TreeObject:
  def __init__(self,output_prefix):
    self.outputName = f"{output_prefix}_tree.root"
    self.events = []    
    
  def add_event(self,*,eventID,pdgCode,sourceSim,ionEnergy_MeV,depositedEnergy_MeV,
                x_nm,y_nm,z_nm,u,v,w,nVacancies,trackLength_nm):
    self.events.append({
      "eventID": eventID,
      "pdgCode": pdgCode,
      "sourceSim": sourceSim,
      "ionEnergy_MeV": ionEnergy_MeV,
      "depositedEnergy_MeV": depositedEnergy_MeV,
      "x_nm": x_nm,
      "y_nm": y_nm,
      "z_mm": z_nm,
      "u": u,
      "v": v,
      "w": w,
      "nVacancies": nVacancies,
      "trackLength_nm": trackLength_nm,
    })

  def write(self):
    output_data = {
      "eventID": np.array([t["eventID"] for t in self.events], dtype="int32"),
      "pdgCode": np.array([t["pdgCode"] for t in self.events], dtype="int32"),
      "sourceSim": np.array([str(t["sourceSim"]) for t in self.events], dtype=object),
      "ionEnergy_MeV": np.array([t["ionEnergy_MeV"] for t in self.events], dtype="float32"),
      "depositedEnergy_MeV": np.array([t["depositedEnergy_MeV"] for t in self.events], dtype="float32"),
      "x_nm": np.array([t["x_nm"] for t in self.events], dtype="float32"),
      "y_nm": np.array([t["y_nm"] for t in self.events], dtype="float32"),
      "z_mm": np.array([t["z_mm"] for t in self.events], dtype="float32"),
      "u": np.array([t["u"] for t in self.events], dtype="float32"),
      "v": np.array([t["v"] for t in self.events], dtype="float32"),
      "w": np.array([t["w"] for t in self.events], dtype="float32"),
      "nVacancies": np.array([t["nVacancies"] for t in self.events], dtype="int32"),
      "trackLength_nm": np.array([t["trackLength_nm"] for t in self.events], dtype="float32"),
    }

    # Write to ROOT file
    with uproot.recreate(self.outputName) as root_file:
      root_file["trackTree"] = output_data