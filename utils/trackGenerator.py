from numba import njit
import numpy as np
import multiprocessing as mp
import tqdm
import os
import h5py
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

#Globals that will be set within each worker
global_trim_file_handles = {}

global_vacancy_grid_size_nm = None
global_keep_bounds_nm = None

#################
##TRACK ROTATOR##
#################
#Takes lists of track coordinates (xs,ys,zs) and a desired rotation direction (given by u,v,w - we check for normalization inside)
#Returns track locations rotated to that direction. 
#The events from TRIM were all thrown in the (1,0,0) direction.
@njit
def getRotatedCoords(xs,ys,zs,u,v,w):
  norm = np.sqrt(u**2 + v**2 + w**2)
  if norm == 0:
    norm = 1
  u = u/norm
  v = v/norm
  w = w/norm

  sinThetaCutoff = 0.00000174532
  n = len(xs)

  xs_out = np.empty(n, dtype=np.float32)
  ys_out = np.empty(n, dtype=np.float32)
  zs_out = np.empty(n, dtype=np.float32)

  # Skip rotation if aligned with x-axis
  cosTheta = u
  if cosTheta > 1:
    cosTheta = 1
  elif cosTheta < -1:
    cosTheta = -1
  sinTheta = np.sqrt(1 - cosTheta * cosTheta)
  #Is there some issue if tracks are oriented nearly 180 degrees backward we haren't accounting for
  if sinTheta < sinThetaCutoff:
    if cosTheta > 0:
      return xs, ys, zs 
    else:
      return -xs, ys, -zs

  # Rotation axis (1,0,0) x (u,v,w)
  kx = 0.
  ky = float(w)
  kz = float(-v)
  k_norm = np.sqrt(ky*ky + kz*kz)
  ky /= k_norm
  kz /= k_norm

  for i in range(n):
    vx, vy, vz = xs[i], ys[i], zs[i]

    # v dot k
    dot = vy * ky + vz * kz

    # k cross v
    cross_x = vy * kz - vz * ky
    cross_y = vz * kx - vx * kz  # = -vx * kz
    cross_z = vx * ky - vy * kx  # = vx * ky

    # Rodrigues
    xs_out[i] = vx * cosTheta + cross_x * sinTheta + kx * dot * (1 - cosTheta)
    ys_out[i] = vy * cosTheta + cross_y * sinTheta + ky * dot * (1 - cosTheta)
    zs_out[i] = vz * cosTheta + cross_z * sinTheta + kz * dot * (1 - cosTheta)

  return xs_out, ys_out, zs_out

####################################
##INIT MULTITHREADED TRACK SAMPLER##
####################################
def initTrackSampler(trim_paths):
  global global_trim_file_handles
  global_trim_file_handles = {}
  for pdg, path in trim_paths.items():
    global_trim_file_handles[pdg] = h5py.File(path, 'r')

###############################
##MULTITHREADED TRACK SAMPLER##
###############################
def trackSampler(recoil):
  
  #Vacancy coords for this event, along with track ID and # of vacancies
  #If we apply a non-zero vacancy_grid_size_nm in our config, we group vacancies into bins of the quoted size
  event_xs, event_ys, event_zs, event_Zs, event_nVacs, event_track_ids = [], [], [], [], [], []
  truth_rows = []

  #Look up tracks by damage_index, so attached tracks can find the track they hang from
  tracks_by_damage_index = {t.damage_index: t for t in recoil.tracks}

  #Step through the tracks in damage_index order. A track always comes after the track it is attached to
  for track in recoil.tracks:
    #Get index in the trim file
    trim_idx = track.trim_index

    #Attached tracks move with the end of the track they hang from: shift by where TRIM ended that track relative to G4
    if track.attachment_index >= 0:
      shift = tracks_by_damage_index[track.attachment_index].shift
      track.start_point = [track.start_point[i] + shift[i] for i in range(3)]
      track.g4_end_point = [track.g4_end_point[i] + shift[i] for i in range(3)]

    #Shift passed on to tracks attached to this one. Only interrupted tracks with a TRIM track move their attachments
    track.shift = [0.,0.,0.]

    #Tracks with no TRIM track produce no TRIM vacancies and don't move, so their end point is their start point.
    #Interrupted ones keep the G4 end point instead, so tracks attached to them stay where G4 put them
    if trim_idx < 0:
      if track.is_interrupted:
        track.end_point = track.g4_end_point
      else:
        track.end_point = track.start_point
      offset_xs = np.empty(0, dtype=np.float32)
      offset_ys = np.empty(0, dtype=np.float32)
      offset_zs = np.empty(0, dtype=np.float32)
      Zs = np.empty(0, dtype=np.uint8)
      nVacs = np.empty(0, dtype=np.float32)
    else:
      #Get trim file
      trim_file = global_trim_file_handles[str(track.pdg)]

      #Get vacancy clouds
      xs,ys,zs = trim_file["xs_nm"][trim_idx],trim_file["ys_nm"][trim_idx],trim_file["zs_nm"][trim_idx]
      Zs = trim_file["displacedAtoms_Z"][trim_idx]
      nVacs = trim_file["nVacs"][trim_idx]

      #PKA collisions in the library entry: positions, and the PKA energy just before each one
      pka_xs,pka_ys,pka_zs = trim_file["pka_xs_nm"][trim_idx],trim_file["pka_ys_nm"][trim_idx],trim_file["pka_zs_nm"][trim_idx]
      pka_energies_eV = trim_file["pka_energies_eV"][trim_idx]

      #PKA endpoint is the last PKA collision in the library entry, unless G4 interrupted the track
      end_x = np.array([pka_xs[-1]],dtype=np.float32)
      end_y = np.array([pka_ys[-1]],dtype=np.float32)
      end_z = np.array([pka_zs[-1]],dtype=np.float32)

      #G4 interrupted this track (in-flight reaction or decay) at end_energy_MeV. Cut the TRIM track where the PKA reaches that energy
      if track.is_interrupted:
        end_energy_eV = track.end_energy_MeV*1e6

        #First collision the PKA reaches below the end energy. Vacancies from it onward never happen
        below = np.where(pka_energies_eV < end_energy_eV)[0]
        if len(below) > 0:
          k = below[0]
          recoilNums = trim_file["recoilNums"][trim_idx]
          cut_mask = recoilNums < k
          xs,ys,zs,Zs,nVacs = xs[cut_mask],ys[cut_mask],zs[cut_mask],Zs[cut_mask],nVacs[cut_mask]

          #The end energy is reached between the previous point and collision k. Interpolate linearly in energy.
          #Before the first collision the previous point is the entry's start, at the origin with the entry's energy
          if k > 0:
            prev_x,prev_y,prev_z,prev_E = pka_xs[k-1],pka_ys[k-1],pka_zs[k-1],pka_energies_eV[k-1]
          else:
            prev_x,prev_y,prev_z,prev_E = 0.,0.,0.,trim_file["ionEnergy_eV"][trim_idx]
          frac = (prev_E - end_energy_eV)/(prev_E - pka_energies_eV[k])
          end_x = np.array([prev_x + frac*(pka_xs[k] - prev_x)],dtype=np.float32)
          end_y = np.array([prev_y + frac*(pka_ys[k] - prev_y)],dtype=np.float32)
          end_z = np.array([prev_z + frac*(pka_zs[k] - prev_z)],dtype=np.float32)


      #Rotate vacancy clounds so pointed in target direction from default TRIM +1,0,0 direction
      rotated_xs, rotated_ys, rotated_zs = getRotatedCoords(xs,ys,zs,track.direction[0],track.direction[1],track.direction[2])
      rotated_end_x,rotated_end_y,rotated_end_z = getRotatedCoords(end_x,end_y,end_z,track.direction[0],track.direction[1],track.direction[2])

      #Offset vacancy clouds so starts at track.start_point instead of (0,0,0)
      offset_xs = rotated_xs + track.start_point[0]
      offset_ys = rotated_ys + track.start_point[1]
      offset_zs = rotated_zs + track.start_point[2]
      offset_end_x = rotated_end_x[0] + track.start_point[0]
      offset_end_y = rotated_end_y[0] + track.start_point[1]
      offset_end_z = rotated_end_z[0] + track.start_point[2]

      #Add end point (PKA endpoint) to track before moving on so we can access it on downstream tracks
      track.end_point = [offset_end_x,offset_end_y,offset_end_z]

      #Interrupted tracks pass on how far TRIM's end point is from G4's
      if track.is_interrupted:
        track.shift = [track.end_point[i] - track.g4_end_point[i] for i in range(3)]

    #A lattice site is left empty where this segment starts (an atom knocked out, or destroyed in a reaction).
    #TRIM tracks begin with the PKA already moving, so this vacancy isn't in them and is added here
    #TODO: decide whether knocked-out host atoms that fail the efficiency cut should still leave a vacancy
    if track.potential_vacancy and (trim_idx >= 0 or track.pdg == 0):
      offset_xs = np.append(offset_xs, np.float32(track.start_point[0]))
      offset_ys = np.append(offset_ys, np.float32(track.start_point[1]))
      offset_zs = np.append(offset_zs, np.float32(track.start_point[2]))
      Zs = np.append(Zs, np.uint8(track.target_Z))
      nVacs = np.append(nVacs, np.float32(1.))

    #Nothing to place for this track
    if len(offset_xs) == 0:
      continue

    #Store this track's unbinned vacancies and its truth row. Binning and the FOV flag happen later in binVacancies
    event_xs.append(offset_xs)
    event_ys.append(offset_ys)
    event_zs.append(offset_zs)
    event_Zs.append(Zs)
    event_nVacs.append(nVacs)
    event_track_ids.append(np.full(len(offset_xs), track.track_id, dtype=np.int64))
    truth_rows.append((track.track_id, recoil.event_id, recoil.source, track.pdg, track.energy_MeV,track.start_point, track.direction,
                       track.recoil_index, track.owner_pdg, track.owner_energy_MeV, track.owner_start_point, track.owner_direction))

  #Return this event's vacancies as flat arrays, or None if it made none
  if not event_xs:
    return None, truth_rows
  vacancies = {"xs_nm": np.concatenate(event_xs).astype(np.float32),
               "ys_nm": np.concatenate(event_ys).astype(np.float32),
               "zs_nm": np.concatenate(event_zs).astype(np.float32),
               "Zs": np.concatenate(event_Zs).astype(np.uint8),
               "nVacs": np.concatenate(event_nVacs).astype(np.float32),
               "track_ids": np.concatenate(event_track_ids)}
  return vacancies, truth_rows

###########
##MAIN FN##
###########
#Place every event's TRIM tracks
#Returns flat unbinned vacancy arrays, and truth arrays for every track with at least one vacancy
def getTracks(recoils,sampling_region,config):

  #Get trim paths for the PDGs in our tracks. Files are named <pdg>.h5. Tracks without a TRIM file have trim_index -1
  trimFolder = config["trim_params"]["trim_folder"]
  pdgs = set(str(track.pdg) for ev in recoils for track in ev.tracks)
  trimPaths = {}
  for pdg in pdgs:
    trimPath = os.path.join(trimFolder,pdg+".h5")
    if os.path.exists(trimPath):
      trimPaths[pdg] = trimPath

  #Place tracks, one event per task
  with mp.Pool(processes=config["nThreads"],initializer=initTrackSampler,initargs=(trimPaths,)) as pool:
    results = list(tqdm.tqdm(pool.imap_unordered(trackSampler, recoils, chunksize=50), total=len(recoils)))

  #Combine events
  vacancy_list = [vacancies for vacancies,truth_rows in results if vacancies is not None]
  all_truth_rows = [row for vacancies,truth_rows in results for row in truth_rows]
  if not vacancy_list:
    print("Warning: no vacancies produced")
    return None, None

  #Flatten, then sort by z and then track ID, so each frame's entries are contiguous and each track is grouped within them
  vacancies = {key: np.concatenate([v[key] for v in vacancy_list]) for key in vacancy_list[0].keys()}

  #Truth arrays, one entry per track that kept at least one vacancy, sorted by track ID for lookups
  all_truth_rows.sort(key=lambda row: row[0])
  truth = {"track_ids": np.array([row[0] for row in all_truth_rows], dtype=np.int64),
           "event_ids": np.array([row[1] for row in all_truth_rows], dtype=np.int64),
           "sources": np.array([row[2] for row in all_truth_rows]),
           "pdgs": np.array([row[3] for row in all_truth_rows], dtype=np.int64),
           "energies_MeV": np.array([row[4] for row in all_truth_rows], dtype=np.float64),
           "start_points_nm": np.array([row[5] for row in all_truth_rows], dtype=np.float64), #(nTracks,3), after any attachment shift
           "directions": np.array([row[6] for row in all_truth_rows], dtype=np.float64), #(nTracks,3), unit vectors
           "owner_recoil_indices": np.array([row[7] for row in all_truth_rows], dtype=np.int64), #Owning ion's recoilIndex within its event
           "owner_pdgs": np.array([row[8] for row in all_truth_rows], dtype=np.int64),
           "owner_energies_MeV": np.array([row[9] for row in all_truth_rows], dtype=np.float64),
           "owner_start_points_nm": np.array([row[10] for row in all_truth_rows], dtype=np.float64), #(nTracks,3)
           "owner_directions": np.array([row[11] for row in all_truth_rows], dtype=np.float64)} #(nTracks,3)

  print(f"{len(vacancies['xs_nm'])} vacancies from {len(truth['track_ids'])} tracks")
  return vacancies, truth

#Bin vacancies onto the vacancy grid (origin at the FOV corner) separately for each track, summing nVacs per voxel. Positions become voxel centers
#A grid size of 0 keeps exact positions. Flags entries within the FOV plus the PSF margin, and sorts by z then track ID
#so each frame's entries are contiguous and each track is grouped within them
def binVacancies(vacancies,sampling_region,config,apply_keep_bounds=True):
  xs, ys, zs = vacancies["xs_nm"], vacancies["ys_nm"], vacancies["zs_nm"]
  nVacs, track_ids = vacancies["nVacs"], vacancies["track_ids"]

  #Key on track ID as well as voxel, so tracks sharing a voxel stay separate entries and keep their labels
  grid_nm = config["vacancy_grid_size_nm"]
  if grid_nm > 0 and len(xs) > 0:
    voxels = np.floor(np.stack([xs, ys, zs], axis=1)/grid_nm).astype(np.int64)
    keys = np.concatenate([track_ids[:,None], voxels], axis=1)
    unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
    nVacs = np.bincount(inverse.ravel(), weights=nVacs)
    track_ids = unique_keys[:,0]
    xs = (unique_keys[:,1] + 0.5)*grid_nm
    ys = (unique_keys[:,2] + 0.5)*grid_nm
    zs = (unique_keys[:,3] + 0.5)*grid_nm

  #Flag entries (voxel centers if binned) within the FOV plus the PSF margin. Diagnostics turn this off to see whole ions
  margin_nm = sampling_region["psf_margin_nm"]
  keep_bounds_nm = [[-margin_nm, fov_nm+margin_nm] for fov_nm in sampling_region["fov_nm"]]
  if not apply_keep_bounds:
    keep_bounds_nm = [[-np.inf, np.inf]]*3
  (xmin,xmax),(ymin,ymax),(zmin,zmax) = keep_bounds_nm
  in_bounds = (xs >= xmin) & (xs < xmax) & (ys >= ymin) & (ys < ymax) & (zs >= zmin) & (zs < zmax)

  binned = {"xs_nm": xs.astype(np.float32),
            "ys_nm": ys.astype(np.float32),
            "zs_nm": zs.astype(np.float32),
            "nVacs": nVacs.astype(np.float32),
            "in_bounds": in_bounds,
            "track_ids": track_ids.astype(np.int64)}
  sort_indices = np.lexsort((binned["track_ids"], binned["zs_nm"]))
  binned = {key: val[sort_indices] for key, val in binned.items()}

  print(f"{len(binned['xs_nm'])} binned entries, {np.sum(binned['in_bounds'])} within the FOV plus PSF margin")
  return binned

#Groups of vacancies that form a visible color center. Vacancies of the species in visible_patterns that are closer than
#aggregation_radius_nm are linked, and linked vacancies form one group (A near B and B near C puts A, B and C together).
#Returns the member indices of each group whose sorted Z composition matches one of visible_patterns
def getCenterGroups(xs,ys,zs,Zs,aggregation_radius_nm,visible_patterns):
  #Only species that appear in some pattern take part in grouping
  pattern_species = sorted(set(Z for pattern in visible_patterns for Z in pattern))
  idx = np.where(np.isin(Zs, pattern_species))[0]
  if len(idx) == 0:
    return []

  #Link vacancies within the aggregation radius, then find connected groups. With no links every vacancy is its own group
  positions = np.stack([xs[idx], ys[idx], zs[idx]], axis=1)
  pairs = cKDTree(positions).query_pairs(aggregation_radius_nm, output_type="ndarray")
  links = coo_matrix((np.ones(len(pairs)), (pairs[:,0], pairs[:,1])), shape=(len(idx), len(idx)))
  nGroups, group_labels = connected_components(links, directed=False)

  #Sort by group label so each group's members are contiguous, then check groups whose size matches some pattern
  visible_set = set(tuple(pattern) for pattern in visible_patterns)
  pattern_sizes = list(set(len(pattern) for pattern in visible_patterns))
  group_sizes = np.bincount(group_labels, minlength=nGroups)
  group_starts = np.concatenate([[0], np.cumsum(group_sizes)[:-1]])
  order = np.argsort(group_labels, kind="stable")
  groups = []
  for g in np.where(np.isin(group_sizes, pattern_sizes))[0]:
    members = idx[order[group_starts[g]:group_starts[g] + group_sizes[g]]]
    if tuple(sorted(Zs[members].tolist())) in visible_set:
      groups.append(members)
  return groups

#Turn vacancies into color centers, grouping each track separately. Each visible group becomes one center at its centroid.
#Without a color_centers block every vacancy is its own center
def formColorCenters(vacancies,config):
  if "color_centers" not in config:
    return {"xs_nm": vacancies["xs_nm"],
            "ys_nm": vacancies["ys_nm"],
            "zs_nm": vacancies["zs_nm"],
            "nCenters": vacancies["nVacs"],
            "track_ids": vacancies["track_ids"]}
  aggregation_radius_nm = config["color_centers"]["aggregation_radius_nm"]
  visible_patterns = config["color_centers"]["visible_patterns"]

  #Sort by track ID so each track's vacancies are contiguous
  order = np.argsort(vacancies["track_ids"], kind="stable")
  xs, ys, zs = vacancies["xs_nm"][order], vacancies["ys_nm"][order], vacancies["zs_nm"][order]
  Zs, track_ids = vacancies["Zs"][order], vacancies["track_ids"][order]
  unique_ids, track_starts = np.unique(track_ids, return_index=True)
  track_ends = np.append(track_starts[1:], len(track_ids))

  center_xs, center_ys, center_zs, center_track_ids = [], [], [], []
  for track_id, start, end in zip(unique_ids, track_starts, track_ends):
    groups = getCenterGroups(xs[start:end], ys[start:end], zs[start:end], Zs[start:end], aggregation_radius_nm, visible_patterns)
    for members in groups:
      center_xs.append(xs[start:end][members].mean())
      center_ys.append(ys[start:end][members].mean())
      center_zs.append(zs[start:end][members].mean())
      center_track_ids.append(track_id)

  centers = {"xs_nm": np.array(center_xs, dtype=np.float32),
             "ys_nm": np.array(center_ys, dtype=np.float32),
             "zs_nm": np.array(center_zs, dtype=np.float32),
             "nCenters": np.ones(len(center_xs), dtype=np.float32),
             "track_ids": np.array(center_track_ids, dtype=np.int64)}
  print(f"{len(center_xs)} color centers from {len(xs)} vacancies")
  return centers