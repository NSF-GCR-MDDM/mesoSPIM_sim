from numba import njit
import numpy as np
import math 
import multiprocessing
import tqdm

################
##TRIM SAMPLER##
################
#Samples TRIM simulation file to pull up tracks within energy_width_MeV of the MC particles energy
def sample_trim_track(trim_sim, energy, energy_width_MeV=0.002):
  E_low = energy - energy_width_MeV
  E_high = energy + energy_width_MeV

  if trim_sim.isSorted:
    #Get bounds encapsulating energy +- energy_width_MeV
    i_start = np.searchsorted(trim_sim.energies_MeV, E_low, side="left")
    i_end   = np.searchsorted(trim_sim.energies_MeV, E_high, side="right")
 
    # No matching TRIM event
    if i_start >= i_end:
      print(f"No trim energy found for TRIM file for {trim_sim.pdg_code} at {energy} MeV")
      return None

    #Get a random entry within bounds
    i = np.random.randint(i_start, i_end)
  else:
    indices = np.where((trim_sim.energies_MeV >= E_low) & (trim_sim.energies_MeV <= E_high))[0]
    if indices.size == 0:
      print(f"No trim energy found for TRIM file for {trim_sim.pdg_code} at {energy} MeV")
      return None
    i = np.random.choice(indices)
      
  return trim_sim.xs_nm[i], trim_sim.ys_nm[i], trim_sim.zs_nm[i], trim_sim.nVacancies[i], trim_sim.energies_MeV[i]

#################
##TRACK ROTATOR##
#################
#Takes lists of track coordinates (xs,ys,zs) and a desired rotation direction (given by u,v,w - we check for normalization inside)
#Returns track locations rotated to that direction. 
#The events from TRIM were all thrown in the (1,0,0) direction.
@njit
def getRotatedCoords(items):
    
    us, vs, ws, xs, ys, zs = items

    sinThetaCutoff = 0.00000174532
    n = len(xs)

    xs_out = np.empty(n, dtype=np.float32)
    ys_out = np.empty(n, dtype=np.float32)
    zs_out = np.empty(n, dtype=np.float32)

    # Skip rotation if aligned with x-axis
    cosTheta = us
    sinTheta = np.sqrt(1 - cosTheta * cosTheta)
    if sinTheta < sinThetaCutoff:
        return xs, ys, zs

    # Rotation axis (1,0,0) x (u,v,w)
    kx, ky, kz = 0., ws, -vs
    k_norm = np.sqrt(ky*ky + kz*kz)
    ky /= k_norm
    kz /= k_norm

    for i in range(n):
        vx, vy, vz = xs[i], ys[i], zs[i]

        # v dot k
        dot = vy * ky + vz * kz

        # k cross v
        cross_x = 0
        cross_y = vz * kx - vx * kz  # = -vx * kz
        cross_z = vx * ky - vy * kx  # = vx * ky

        # Rodrigues
        xs_out[i] = vx * cosTheta + cross_x * sinTheta + kx * dot * (1 - cosTheta)
        ys_out[i] = vy * cosTheta + cross_y * sinTheta + ky * dot * (1 - cosTheta)
        zs_out[i] = vz * cosTheta + cross_z * sinTheta + kz * dot * (1 - cosTheta)

    return xs_out, ys_out, zs_out

def trackProcessor(config):
  #Calculate volume we're imaging TODO: This isn't that generic if we're talking TEM images, for example. May want to change var name
  xmin_um = -config.image_size_pixels[0]*config.pixel_size_um/2.
  xmax_um = config.image_size_pixels[0]*config.pixel_size_um/2.
  ymin_um = -config.image_size_pixels[1]*config.pixel_size_um/2.
  ymax_um = config.image_size_pixels[1]*config.pixel_size_um/2.
  zmin_um = 0
  zmax_um = config.num_slices_z*config.slice_depth_um

  imaged_volume_um3 = config.image_size_pixels[0]*config.pixel_size_um*config.image_size_pixels[1]**config.pixel_size_um*config.num_slices_z*config.slice_depth_um
  imaged_volume_cm3 = imaged_volume_um3*math.pow(10,-12)
  
  #Will hold our tracks:
  all_pdg_codes = []
  all_xs_nm, all_ys_nm, all_zs_nm = [], [], []
  all_nVacancies = []
  all_trim_energies = []

  all_us, all_vs, all_ws = [], [], []
  all_recoil_energies = []

  #Loop through MC files:
  for sim in config.MC_sims:
    events_to_gen = int(round(sim.events_per_cm3_per_day * config.run_time_days * imaged_volume_cm3))

    #Sample events_to_gen entries from MC sim. Get energies, pdgs, us, vs, ws
    sampled_indices = np.random.randint(0,sim.pdg_codes.size,events_to_gen)

    sampled_energies_MeV = sim.energies_MeV[sampled_indices]
    sampled_pdg_codes = sim.pdg_codes[sampled_indices]
    sampled_us = sim.us[sampled_indices]
    sampled_vs = sim.vs[sampled_indices]
    sampled_ws = sim.ws[sampled_indices]

    #Load trim tracks into lists
    unique_pdg_codes = np.unique(sampled_pdg_codes)
    for pdg_code in unique_pdg_codes:
       if pdg_code in config.Trim_pdg_codes:
        mask = (sampled_pdg_codes==pdg_code)
        particle_energies_MeV = sampled_energies_MeV[mask]
        particle_us = sampled_us[mask]
        particle_vs = sampled_vs[mask]
        particle_ws = sampled_ws[mask]

        trim_sim = config.Trim_sims[config.Trim_pdg_codes.index(pdg_code)]

        for i,energy in enumerate(particle_energies_MeV):
          result = sample_trim_track(trim_sim, energy)
          if result is None:
            continue

          xs, ys, zs, nVacancies, track_energy = result

          all_pdg_codes.append(pdg_code)
          all_xs_nm.append(xs)
          all_ys_nm.append(ys)
          all_zs_nm.append(zs)
          all_nVacancies.append(nVacancies)
          all_trim_energies.append(track_energy)
          all_recoil_energies.append(energy)
          all_us.append(particle_us[i])
          all_vs.append(particle_vs[i])
          all_ws.append(particle_ws[i])
    else:
      print(f"No TRIM file for pdg_code {pdg_code} supplied")

  #Normalize rotation vectors:
  all_us = np.array(all_us)
  all_vs = np.array(all_vs)
  all_ws = np.array(all_ws)
  norms = np.sqrt(all_us**2 + all_vs**2 + all_ws**2)
  norms = np.where(norms == 0, 1, norms)
  all_us = all_us/norms
  all_vs = all_vs/norms
  all_ws = all_ws/norms
  print("Normalized directions")

  #Rotate TRIM tracks
  p = multiprocessing.Pool(config.nThreads)
  items = [(all_us[i],all_vs[i],all_ws[i],all_xs_nm[i],all_ys_nm[i],all_zs_nm[i]) for i in range(0,all_us.size)]
  results=list(tqdm.tqdm(p.imap_unordered(getRotatedCoords,items,chunksize=50),total=(all_us.size),disable=False))
  p.close()
  p.join()
  print("Rotated TRIM tracks to match directions")
  rotated_xs_nm, rotated_ys_nm, rotated_zs_nm = zip(*results)
  nTracks = len(rotated_xs_nm)

  #Offset trim tracks
  sampled_xs_origins_nm = np.random.uniform(xmin_um, xmax_um, nTracks)*1000
  sampled_ys_origins_nm = np.random.uniform(ymin_um, ymax_um, nTracks)*1000
  sampled_zs_origins_nm = np.random.uniform(zmin_um, zmax_um, nTracks)*1000
  offset_xs_nm = [rotated_xs_nm[i] + sampled_xs_origins_nm[i] for i in range(nTracks)]
  offset_ys_nm = [rotated_ys_nm[i] + sampled_ys_origins_nm[i] for i in range(nTracks)]
  offset_zs_nm = [rotated_zs_nm[i] + sampled_zs_origins_nm[i] for i in range(nTracks)]
  print("Applied track offsets")

  #Remove coordinates outside imaged volume
  final_track_xs = []
  final_track_ys = []
  final_track_zs = []
  final_track_nVacancies = []
  final_track_pdg_codes = []
  final_track_trim_energies = []
  final_track_recoil_energies = []
  for i in range(0,nTracks):
    xs=offset_xs_nm[i]
    ys=offset_ys_nm[i]
    zs=offset_zs_nm[i]
    nVacs=all_nVacancies[i]
    mask = ((xs >= xmin_um*1000) & (xs <= xmax_um*1000) &
            (ys >= ymin_um*1000) & (ys <= ymax_um*1000) &
            (zs >= zmin_um*1000) & (zs <= zmax_um*1000))
    if np.count_nonzero(mask) == 0:
      continue
    final_track_xs.append(xs[mask])
    final_track_ys.append(ys[mask])
    final_track_zs.append(zs[mask])
    final_track_nVacancies.append(nVacs[mask])
    final_track_pdg_codes.append(all_pdg_codes[i])
    final_track_trim_energies.append(all_trim_energies[i])
    final_track_recoil_energies.append(all_recoil_energies[i])
  print("Clipped tracks extending beyond image")

  #Return tracks, true parameters
  return {
    "pdg_codes": np.array(final_track_pdg_codes),
    "trim_energies": np.array(final_track_trim_energies),
    "recoil_energies": np.array(final_track_recoil_energies),
    "xs_nm": final_track_xs,
    "ys_nm": final_track_ys,
    "zs_nm": final_track_zs,
    "nVacancies": final_track_nVacancies
  }
