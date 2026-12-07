import numpy as np
import matplotlib.pyplot as plt

#Diagnostic histograms, saved as PNGs (no plot windows). Called automatically from mesoSPIM_sim.py
#Rates are per cm3 per day: each event is weighted by its source's weight, 1/(sampling volume in cm3 * run time in days),
#passed in as source_weights = {source name: weight}
#Everything is grouped by the owning ion from the G4 recoilTree (e.g. alpha, triton, scattered host), one entry per ion.
#Non-ion owners (e.g. a neutron owning the vacancy of a nucleus it destroyed) are left out

#Names for common species. Anything else is labeled by its PDG code
pdg_names = {2212:"p", 1000010020:"d", 1000010030:"t", 1000020040:"alpha",
             1000030060:"6Li", 1000030070:"7Li", 1000090190:"19F",
             1000090200:"20F"}

def getName(pdg):
  return pdg_names.get(int(pdg), str(int(pdg)))

#Protons and nuclei, same definition as IsIon in the G4 sim
def isIon(pdg):
  return pdg == 2212 or (pdg >= 1000000000 and pdg < 1010000000 and (pdg // 10000) % 1000 > 0)

#Energy spectrum of the owning ions, one curve per species. Call after genRecoils
def plotOwnerEnergies(recoils,source_weights,filename):
  #One entry per owning ion: tracks with the same recoil_index in an event share an owner
  energies_MeV = {}
  weights = {}
  for ev in recoils:
    seen = set()
    for t in ev.tracks:
      if t.recoil_index in seen or not isIon(int(t.owner_pdg)):
        continue
      seen.add(t.recoil_index)
      energies_MeV.setdefault(int(t.owner_pdg), []).append(t.owner_energy_MeV)
      weights.setdefault(int(t.owner_pdg), []).append(source_weights[ev.source])

  species = sorted(energies_MeV)
  all_energies = np.concatenate([np.array(energies_MeV[pdg]) for pdg in species])

  #10 keV bins, starting from the 10 keV boundary below the lowest energy
  fig, ax = plt.subplots()
  bins = np.arange(np.floor(all_energies.min()/0.01)*0.01, all_energies.max() + 0.02, 0.01)

  #Rate per 10 keV bin per cm3 per day
  ymin = np.inf
  total_rates = np.zeros(len(bins)-1)
  for pdg in species:
    rates, _ = np.histogram(energies_MeV[pdg], bins=bins, weights=weights[pdg])
    ax.stairs(rates, bins, label=getName(pdg))
    total_rates += rates
    ymin = min(ymin, rates[rates > 0].min())
  ax.stairs(total_rates, bins, color="black", label="Total")
  ymax = total_rates.max()
  ax.set_yscale("log")
  #Set the y range explicitly. A spectrum that is all one value (e.g. capture products) otherwise collapses the log axis
  ax.set_ylim(ymin/2., 2.*ymax)
  ax.set_xlabel("Ion energy (MeV)")
  ax.set_xlim(left=0)
  ax.set_ylabel("Ions / 10 keV / cm$^3$ / day")
  ax.legend()
  fig.savefig(filename, dpi=150)
  plt.close(fig)
  print(f"Saved {filename}")

#Total vacancies (or whatever weight_key holds, e.g. nCenters) per owning ion, and that ion's truth row.
#An ion is identified by (event ID, owner recoil index)
#Truth is sorted by track ID, so each vacancy's truth row is found with searchsorted
def getVacanciesPerOwner(vacancies,truth,weight_key="nVacs"):
  truth_idx = np.searchsorted(truth["track_ids"], vacancies["track_ids"])
  owner_keys = np.stack([truth["event_ids"][truth_idx], truth["owner_recoil_indices"][truth_idx]], axis=1)
  unique_owners, first_idx, inverse = np.unique(owner_keys, axis=0, return_index=True, return_inverse=True)
  nVacs_per_owner = np.bincount(inverse.ravel(), weights=vacancies[weight_key])
  owner_truth_idx = truth_idx[first_idx]
  return nVacs_per_owner, owner_truth_idx

#Histogram of the number of vacancies per owning ion, one curve per species. Call after getTracks
#Also plots color centers per ion: pass the centers from formColorCenters with weight_key="nCenters" and a matching label.
#Only ions with at least one entry are included, so ions with no centers are missing from the zero bin
def plotVacanciesPerOwner(vacancies,truth,source_weights,filename,weight_key="nVacs",label="Vacancies"):
  if len(vacancies["track_ids"]) == 0:
    print(f"No entries, skipping {filename}")
    return
  nVacs_per_owner, owner_truth_idx = getVacanciesPerOwner(vacancies,truth,weight_key)
  pdgs = truth["owner_pdgs"][owner_truth_idx]
  owner_weights = np.array([source_weights[s] for s in truth["sources"][owner_truth_idx]])

  species = [pdg for pdg in sorted(np.unique(pdgs)) if isIon(int(pdg))]
  data = [nVacs_per_owner[pdgs == pdg] for pdg in species]
  data_weights = [owner_weights[pdgs == pdg] for pdg in species]
  labels = [getName(pdg) for pdg in species]

  bins = np.linspace(0, max(d.max() for d in data), 50)
  fig, ax = plt.subplots()
  ax.hist(data, bins=bins, weights=data_weights, histtype="step", label=labels)
  ax.hist(np.concatenate(data), bins=bins, weights=np.concatenate(data_weights), histtype="step", color="black", label="Total")
  ax.set_yscale("log")
  ax.set_xlim(left=0)
  ax.set_xlabel(label)
  ax.set_ylabel("Ions / bin / cm$^3$ / day")
  ax.legend()
  fig.savefig(filename, dpi=150)
  plt.close(fig)
  print(f"Saved {filename}")

#Vacancy profile of each owning ion species along the ion's initial direction, measured from its start. Two plots:
#the average per ion (vacancies per ion per um) saved to filename_per_ion, and the rate (vacancies per um per cm3 per day) saved to filename_rate
#Also plots color centers: pass the centers from formColorCenters with weight_key="nCenters" and a matching label.
#The per-ion average counts only ions with at least one entry, so for centers it is per ion that made a center
def plotOwnerProfiles(vacancies,truth,source_weights,filename_per_ion,filename_rate,binWidth_um=0.25,weight_key="nVacs",label="Vacancies"):
  if len(vacancies["track_ids"]) == 0:
    print(f"No entries, skipping {filename_per_ion} and {filename_rate}")
    return
  truth_idx = np.searchsorted(truth["track_ids"], vacancies["track_ids"])
  pdgs = truth["owner_pdgs"][truth_idx]
  event_ids = truth["event_ids"][truth_idx]
  owner_indices = truth["owner_recoil_indices"][truth_idx]
  vac_weights = np.array([source_weights[s] for s in truth["sources"][truth_idx]])

  #Vacancy positions relative to their owning ion's start, projected onto its initial direction
  rel = np.stack([vacancies["xs_nm"], vacancies["ys_nm"], vacancies["zs_nm"]], axis=1) - truth["owner_start_points_nm"][truth_idx]
  along_um = np.sum(rel*truth["owner_directions"][truth_idx], axis=1)*1e-3

  species = [pdg for pdg in sorted(np.unique(pdgs)) if isIon(int(pdg))]

  #Each species, then all ion species together as the total
  groups = [(getName(pdg), pdgs == pdg, None) for pdg in species]
  groups.append(("Total", np.isin(pdgs, species), "black"))

  #Profiles start at the ion's start. The few vacancies just behind it (grid binning, backward recoils) are left out
  bins = np.arange(0., along_um[groups[-1][1]].max() + binWidth_um, binWidth_um)

  fig_ion, ax_ion = plt.subplots()
  fig_rate, ax_rate = plt.subplots()
  for name, mask, color in groups:
    nIons = len(np.unique(np.stack([event_ids[mask], owner_indices[mask]], axis=1), axis=0))
    #The per-ion average only makes sense for a single species, so the total goes on the rate plot only
    if name != "Total":
      ax_ion.hist(along_um[mask], bins=bins, weights=vacancies[weight_key][mask]/nIons/binWidth_um, histtype="step", color=color, label=name)
    ax_rate.hist(along_um[mask], bins=bins, weights=vacancies[weight_key][mask]*vac_weights[mask]/binWidth_um, histtype="step", color=color, label=name)

  for ax in (ax_ion, ax_rate):
    ax.set_xlim(left=0)
    ax.set_xlabel("Distance along ion's initial direction (um)")
    ax.set_yscale("log")
    ax.legend()
  ax_ion.set_ylabel(f"{label} / ion / um")
  ax_rate.set_ylabel(f"{label} / um / cm$^3$ / day")
  for fig, filename in ((fig_ion, filename_per_ion), (fig_rate, filename_rate)):
    fig.savefig(filename, dpi=150)
    plt.close(fig)
    print(f"Saved {filename}")